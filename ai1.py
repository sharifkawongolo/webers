import math
import os
import time
import random
import numpy as np
from pprint import pprint


# ---------- SETTINGS ----------
dim = 64                    # how many numbers describe each word
n_heads = 4                 # how many attention heads (each one looks for a different thing)
n_layers = 2                # how many attention + feed-forward blocks are stacked
ffn_size = 256              # size of the feed-forward layer inside each block
context = 32                # how many words the model reads at once
batch_size = 16             # how many windows of text it learns from at the same time
steps = 1500                # how many learning steps
learning_rate = 0.003       # how big each correction is
clip_norm = 1.0             # the total correction is never bigger than this (keeps training stable)
max_vocab = 3000            # only the most common words get their own place, the rest become <unk>
temperature = 0.8           # higher = more varied, lower = more certain
top_k = 8                   # only the 8 most likely words can be chosen
max_words = 30
retrain = True              # False = load the saved model if it exists, no training
model_file = "temu_model.npz"
run_gradient_check = False  # True = proves the backward code is correct, then continues
head_dim = dim // n_heads


# ---------- THE TEXT: training.txt if it exists, otherwise the Oakhaven paragraph ----------
if os.path.exists("training.txt") :
    file = open("training.txt" , "r" , encoding = "utf-8")
    section = file.read()
    file.close()
else :
    section = """The rain in the city of Oakhaven had been falling for three days straight, a relentless, grey curtain that turned
the cobblestones into rivers of slate. Elara stood on the balcony of her cramped apartment, the view of the city
stretching out below her like a jagged, grey map. She was looking for something specific: the "Golden Key," a
relic said to grant the holder access to the hidden archives of the city, a place where the history of Oakhaven
was not written in books, but etched into the very stones of the walls."""


# ---------- CLEAN WORDS (removes punctuation, and puts <end> where a sentence finishes) ----------
def clean_text(text) :
    cleaned = []
    for word in text.lower().split() :
        clean = ""
        for letter in word :
            if letter.isalpha() or letter == "'" :
                clean += letter
        if clean != "" :
            cleaned.append(clean)
        if word.rstrip("\"')").endswith((".", "?", "!")) and len(cleaned) > 0 and cleaned[-1] != "<end>" :
            cleaned.append("<end>")
    return cleaned

stream = clean_text(section)


# ---------- SOFTMAX (the same as before, but it works on a whole table of scores at once) ----------
def softmax(scores) :
    biggest = scores.max(axis = -1 , keepdims = True)
    exps = np.exp(scores - biggest)
    return exps / exps.sum(axis = -1 , keepdims = True)


# ---------- THE MODEL'S NUMBERS ----------
def make_params(vocab_size) :
    params = {}
    params["E"] = np.random.randn(vocab_size , dim) * 0.1       # one vector per word (also used to score the next word)
    params["P"] = np.random.randn(context , dim) * 0.1          # one vector per position
    for l in range(n_layers) :
        p = f"l{l}_"
        params[p + "ln1g"] = np.ones(dim)
        params[p + "ln1b"] = np.zeros(dim)
        params[p + "Wq"] = np.random.randn(dim , dim) / math.sqrt(dim)      # question
        params[p + "Wk"] = np.random.randn(dim , dim) / math.sqrt(dim)      # label
        params[p + "Wv"] = np.random.randn(dim , dim) / math.sqrt(dim)      # content
        params[p + "Wo"] = np.random.randn(dim , dim) / math.sqrt(dim)      # mixes the heads together
        params[p + "ln2g"] = np.ones(dim)
        params[p + "ln2b"] = np.zeros(dim)
        params[p + "W1"] = np.random.randn(dim , ffn_size) / math.sqrt(dim)
        params[p + "c1"] = np.zeros(ffn_size)
        params[p + "W2"] = np.random.randn(ffn_size , dim) / math.sqrt(ffn_size)
        params[p + "c2"] = np.zeros(dim)
    params["gf"] = np.ones(dim)
    params["bf"] = np.zeros(dim)
    return params


mask = np.tril(np.ones((context , context))) > 0        # True where a word may look (itself and earlier words)


def split_heads(a) :
    B , T , D = a.shape
    return a.reshape(B , T , n_heads , head_dim).transpose(0 , 2 , 1 , 3)

def merge_heads(a) :
    B , H , T , hd = a.shape
    return a.transpose(0 , 2 , 1 , 3).reshape(B , T , dim)


def layer_norm_forward(x , g , b) :
    # keeps the numbers of every word at a steady size, so deep stacks stay stable
    mean = x.mean(axis = -1 , keepdims = True)
    var = x.var(axis = -1 , keepdims = True)
    inv = 1.0 / np.sqrt(var + 1e-5)
    xhat = (x - mean) * inv
    return xhat * g + b , (xhat , inv , g)

def layer_norm_backward(dy , cache) :
    xhat , inv , g = cache
    dg = (dy * xhat).sum(axis = (0 , 1))
    db = dy.sum(axis = (0 , 1))
    dxhat = dy * g
    dx = inv * (dxhat - dxhat.mean(axis = -1 , keepdims = True) - xhat * (dxhat * xhat).mean(axis = -1 , keepdims = True))
    return dx , dg , db


def forward(params , x_ids) :
    B , T = x_ids.shape

    # 1. every word = its word vector + its position vector
    x = params["E"][x_ids] + params["P"][:T]

    caches = []
    for l in range(n_layers) :
        p = f"l{l}_"

        # 2. attention: every word looks at all earlier words, in several heads at once
        n1 , ln1 = layer_norm_forward(x , params[p + "ln1g"] , params[p + "ln1b"])
        qh = split_heads(n1 @ params[p + "Wq"])
        kh = split_heads(n1 @ params[p + "Wk"])
        vh = split_heads(n1 @ params[p + "Wv"])
        scores = (qh @ kh.transpose(0 , 1 , 3 , 2)) / math.sqrt(head_dim)
        scores = np.where(mask[:T , :T] , scores , -1e9)        # nobody looks at future words
        att = softmax(scores)                                   # how much attention goes to each earlier word
        ctxf = merge_heads(att @ vh)                            # mix the contents using the attention
        x = x + ctxf @ params[p + "Wo"]                         # residual: add the result to what the word already had

        # 3. feed-forward: every word is processed on its own by a small network
        n2 , ln2 = layer_norm_forward(x , params[p + "ln2g"] , params[p + "ln2b"])
        h1 = n2 @ params[p + "W1"] + params[p + "c1"]
        act = np.maximum(h1 , 0)                                # ReLU
        x = x + act @ params[p + "W2"] + params[p + "c2"]

        caches.append({"n1" : n1 , "ln1" : ln1 , "qh" : qh , "kh" : kh , "vh" : vh , "att" : att , "ctxf" : ctxf ,
                       "n2" : n2 , "ln2" : ln2 , "h1" : h1 , "act" : act})

    # 4. score every word in the vocabulary as the next word
    nf , lnf = layer_norm_forward(x , params["gf"] , params["bf"])
    logits = nf @ params["E"].T
    return logits , (x_ids , caches , nf , lnf)


def backward(params , cache , dlogits) :
    x_ids , caches , nf , lnf = cache
    B , T = x_ids.shape
    grads = {}

    grads["E"] = dlogits.reshape(B * T , -1).T @ nf.reshape(B * T , dim)
    dnf = dlogits @ params["E"]
    dx , grads["gf"] , grads["bf"] = layer_norm_backward(dnf , lnf)

    for l in reversed(range(n_layers)) :
        p = f"l{l}_"
        c = caches[l]

        # feed-forward
        grads[p + "W2"] = c["act"].reshape(B * T , ffn_size).T @ dx.reshape(B * T , dim)
        grads[p + "c2"] = dx.sum(axis = (0 , 1))
        dh1 = (dx @ params[p + "W2"].T) * (c["h1"] > 0)
        grads[p + "W1"] = c["n2"].reshape(B * T , dim).T @ dh1.reshape(B * T , ffn_size)
        grads[p + "c1"] = dh1.sum(axis = (0 , 1))
        dxn , grads[p + "ln2g"] , grads[p + "ln2b"] = layer_norm_backward(dh1 @ params[p + "W1"].T , c["ln2"])
        dx = dx + dxn

        # attention
        grads[p + "Wo"] = c["ctxf"].reshape(B * T , dim).T @ dx.reshape(B * T , dim)
        dctx = split_heads(dx @ params[p + "Wo"].T)
        datt = dctx @ c["vh"].transpose(0 , 1 , 3 , 2)
        dvh = c["att"].transpose(0 , 1 , 3 , 2) @ dctx
        dscores = c["att"] * (datt - (datt * c["att"]).sum(axis = -1 , keepdims = True))    # backward through the softmax
        dscores = dscores / math.sqrt(head_dim)
        dqh = dscores @ c["kh"]
        dkh = dscores.transpose(0 , 1 , 3 , 2) @ c["qh"]
        dq = merge_heads(dqh)
        dk = merge_heads(dkh)
        dv = merge_heads(dvh)
        n1f = c["n1"].reshape(B * T , dim)
        grads[p + "Wq"] = n1f.T @ dq.reshape(B * T , dim)
        grads[p + "Wk"] = n1f.T @ dk.reshape(B * T , dim)
        grads[p + "Wv"] = n1f.T @ dv.reshape(B * T , dim)
        dn1 = dq @ params[p + "Wq"].T + dk @ params[p + "Wk"].T + dv @ params[p + "Wv"].T
        dxn , grads[p + "ln1g"] , grads[p + "ln1b"] = layer_norm_backward(dn1 , c["ln1"])
        dx = dx + dxn

    np.add.at(grads["E"] , x_ids , dx)                  # the word vectors get their share of the error
    grads["P"] = np.zeros_like(params["P"])
    grads["P"][:T] = dx.sum(axis = 0)
    return grads


def loss_and_grads(params , x_ids , y_ids) :
    logits , cache = forward(params , x_ids)
    probs = softmax(logits)
    B , T = y_ids.shape
    rows = np.arange(B)[: , None]
    cols = np.arange(T)[None , :]
    loss = -np.log(probs[rows , cols , y_ids] + 1e-12).mean()      # cross-entropy, same as before

    dlogits = probs.copy()
    dlogits[rows , cols , y_ids] -= 1.0                            # probability of every word, minus 1 for the right one
    dlogits /= (B * T)
    return loss , backward(params , cache , dlogits)


# ---------- PROOF THAT THE BACKWARD CODE IS CORRECT (nudge a number, see if the loss changes as predicted) ----------
def check_gradients(params , x_ids , y_ids) :
    loss , grads = loss_and_grads(params , x_ids , y_ids)
    worst = 0.0
    for key in params :
        for trial in range(3) :
            index = tuple(np.random.randint(0 , size) for size in params[key].shape)
            old = params[key][index]
            params[key][index] = old + 1e-5
            plus , g = loss_and_grads(params , x_ids , y_ids)
            params[key][index] = old - 1e-5
            minus , g = loss_and_grads(params , x_ids , y_ids)
            params[key][index] = old
            numeric = (plus - minus) / 2e-5
            error = abs(numeric - grads[key][index]) / (abs(numeric) + abs(grads[key][index]) + 1e-9)
            if error > worst :
                worst = error
    print(f"gradient check : worst relative error {worst:.2e}  (anything under 1e-4 means the backward code is correct)")


# ---------- WORDS -> IDS ----------
def save_model(params , word_list) :
    config = np.array([dim , n_heads , n_layers , ffn_size , context])
    np.savez(model_file , words = np.array(word_list) , config = config , **params)

def load_model() :
    data = np.load(model_file)
    if list(data["config"]) != [dim , n_heads , n_layers , ffn_size , context] :
        return None , None
    params = {}
    for key in data.files :
        if key != "words" and key != "config" :
            params[key] = data[key]
    return params , data["words"].tolist()

params = None
word_list = None
if not retrain and os.path.exists(model_file) :
    params , word_list = load_model()
    if params is None :
        print("the saved model has different settings, training a new one")

if word_list is None :
    counts = {}
    for w in stream :
        counts[w] = counts.get(w , 0) + 1
    ranked_words = sorted(counts , key = lambda w : counts[w] , reverse = True)
    word_list = ["<unk>" , "<end>"]
    for w in ranked_words :
        if w != "<end>" and len(word_list) < max_vocab :
            word_list.append(w)

word_id = {}
for i , w in enumerate(word_list) :
    word_id[w] = i
vocab_size = len(word_list)
unk_id = word_id["<unk>"]
end_id = word_id["<end>"]

all_ids = np.array([word_id.get(w , unk_id) for w in stream])
split = int(len(all_ids) * 0.9)
train_ids = all_ids[:split]
val_ids = all_ids[split:]
if len(val_ids) < context + 2 :
    print("not enough text for a separate validation part, validation uses the training text")
    val_ids = train_ids
print(f"words in the text : {len(stream)}   vocabulary : {vocab_size}")


def get_batch(data) :
    starts = np.random.randint(0 , len(data) - context - 1 , size = batch_size)
    x = np.stack([data[s : s + context] for s in starts])
    y = np.stack([data[s + 1 : s + context + 1] for s in starts])
    return x , y


# ---------- TRAINING ----------
if params is None :
    params = make_params(vocab_size)
    print(f"numbers in the model : {sum(p.size for p in params.values())}")

    if run_gradient_check :
        x , y = get_batch(train_ids)
        check_gradients(params , x[:2 , :8] , y[:2 , :8])

    adam_m = {}
    adam_v = {}
    for key in params :
        adam_m[key] = np.zeros_like(params[key])
        adam_v[key] = np.zeros_like(params[key])

    started = time.time()
    running = 0.0
    for step in range(1 , steps + 1) :
        # learning rate: starts small, grows for 50 steps, then slowly shrinks to 10 percent
        lr = learning_rate * min(1.0 , step / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))

        x , y = get_batch(train_ids)
        loss , grads = loss_and_grads(params , x , y)

        total = 0.0
        for key in grads :
            total += (grads[key] ** 2).sum()
        total = math.sqrt(total)
        if total > clip_norm :
            for key in grads :
                grads[key] *= clip_norm / total

        # Adam: every number gets its own step size, which makes learning much faster than plain subtraction
        for key in params :
            adam_m[key] = 0.9 * adam_m[key] + 0.1 * grads[key]
            adam_v[key] = 0.999 * adam_v[key] + 0.001 * grads[key] ** 2
            m_hat = adam_m[key] / (1 - 0.9 ** step)
            v_hat = adam_v[key] / (1 - 0.999 ** step)
            params[key] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        running += loss
        if step % 100 == 0 or step == steps :
            print(f"step {step} : loss {running / (100 if step % 100 == 0 else step % 100):.4f}   ({time.time() - started:.0f}s)")
            running = 0.0

    save_model(params , word_list)


# ---------- HOW GOOD IS IT ON TEXT IT WAS NOT TRAINED ON ----------
def evaluate(data , max_windows = 256) :
    starts = list(range(0 , len(data) - context - 1 , context))[:max_windows]
    total_loss = 0.0
    top1 = 0
    top5 = 0
    count = 0
    for i in range(0 , len(starts) , batch_size) :
        chunk = starts[i : i + batch_size]
        x = np.stack([data[s : s + context] for s in chunk])
        y = np.stack([data[s + 1 : s + context + 1] for s in chunk])
        logits , cache = forward(params , x)
        probs = softmax(logits)
        rows = np.arange(len(chunk))[: , None]
        cols = np.arange(context)[None , :]
        total_loss += -np.log(probs[rows , cols , y] + 1e-12).sum()
        best = np.argsort(logits , axis = -1)[: , : , -5:]
        top1 += (best[: , : , -1] == y).sum()
        top5 += (best == y[: , : , None]).any(axis = -1).sum()
        count += y.size
    return total_loss / count , top1 / count , top5 / count

loss_v , a1 , a5 = evaluate(val_ids)
print(f"model    : loss {loss_v:.3f}   perplexity {math.exp(loss_v):.1f}   top-1 {a1 * 100:.1f}%   top-5 {a5 * 100:.1f}%")


# ---------- A SIMPLE COUNTING MODEL TO COMPARE WITH (it only knows the one word before) ----------
if vocab_size <= 5000 :
    pair_counts = np.zeros((vocab_size , vocab_size))
    np.add.at(pair_counts , (train_ids[:-1] , train_ids[1:]) , 1)
    word_counts = np.bincount(train_ids , minlength = vocab_size) + 1.0
    unigram = word_counts / word_counts.sum()
    bigram = (pair_counts + 1.0 * unigram[None , :]) / (pair_counts.sum(axis = 1 , keepdims = True) + 1.0)
    previous = val_ids[:-1]
    nxt = val_ids[1:]
    b_loss = -np.log(bigram[previous , nxt]).mean()
    b_top1 = (bigram[previous].argmax(axis = 1) == nxt).mean()
    print(f"counting : loss {b_loss:.3f}   perplexity {math.exp(b_loss):.1f}   top-1 {b_top1 * 100:.1f}%")


# ---------- WHICH WORDS DID THE MODEL DECIDE ARE RELATED ----------
def nearest(word , how_many = 5) :
    E = params["E"]
    unit = E / np.linalg.norm(E , axis = 1 , keepdims = True)
    sims = unit @ unit[word_id[word]]
    result = []
    for i in np.argsort(-sims) :
        if word_list[i] not in (word , "<unk>" , "<end>") :
            result.append((word_list[i] , sims[i]))
        if len(result) == how_many :
            break
    return result


# ---------- CHAT ----------
print()
print("type the start of a sentence, 'related word' to see related words, or 'quit'")

while True :
    user_input = input("temu : ")

    if user_input == "quit" :
        break

    if user_input.startswith("related ") :
        target_word = clean_text(user_input[8:])
        if len(target_word) > 0 and target_word[0] in word_id :
            for w , sim in nearest(target_word[0]) :
                print(f"   {w} : {sim:.2f}")
        else :
            print("   the model does not know that word")
        continue

    sentence = []
    for w in clean_text(user_input) :
        if w in word_id :
            sentence.append(w)
        else :
            print(f"   (the model has never seen '{w}', skipping it)")

    if len(sentence) == 0 :
        print("   nothing the model knows, try other words")
        continue

    for count_step in range(max_words) :
        ids = [end_id] + [word_id[w] for w in sentence]     # <end> in front means "a new sentence starts here"
        ids = ids[-context:]

        logits , cache = forward(params , np.array([ids]))
        last = logits[0 , -1].copy()
        last[unk_id] = -1e9
        cutoff = np.sort(last)[-top_k]
        last[last < cutoff] = -1e9                          # only the top_k words can be chosen
        probs = softmax(last / temperature)

        top = ""
        for i in np.argsort(-probs)[:3] :
            top += f"{word_list[i]} ({probs[i]:.2f})  "

        seen = cache[1][-1]["att"][0 , : , -1 , :].mean(axis = 0)       # attention of the last layer, averaged over heads
        attention = ""
        for i in np.argsort(-seen)[:3] :
            attention += f"{word_list[ids[i]]} ({seen[i]:.2f})  "
        print(f"step {count_step + 1} : {top}| attending to : {attention}")

        chosen = int(np.random.choice(vocab_size , p = probs))
        if chosen == end_id :
            break
        sentence.append(word_list[chosen])

    print("prediction :", " ".join(sentence))
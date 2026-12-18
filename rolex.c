#include <stdio.h>
#define EGG 500
#define VEGE 1000
#define CHAP 1000

int main(void) {
    int egg, chap, cash, cost, change;

    printf("enter number of eggs : ");
    scanf("%d", &egg);

    printf("enter number of chapati : ");
    scanf("%d", &chap);

    printf("enter cash : ");
    scanf("%d", &cash);

    cost = (egg * EGG) + (CHAP * chap) + VEGE;
    change = cash - cost;

    printf("CHANGE : %d\n", change);

    return 0;
}

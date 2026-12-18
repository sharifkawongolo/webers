#include <stdio.h>

int main(void) {
    int rain, crop;
    printf("\n");
    scanf("%d", &rain);

    if (rain < 0 || rain > 300) {
        printf(" \n");
        return 1;
    } else {
        printf("1.Maize \n 2.Beans \n 3.Coffe \n 4.Matooke \n");
        scanf("%d", &crop);

        if (rain >= 0 && rain <= 9) {
            printf("too dry , do not plant . water young plants \n");

            if (crop == 1) {
                printf("Tip -- weed the maize after 3 weeks\n");
            } else if (crop == 2) {
                printf("HELLO\n");
            } else if (crop == 3) {
                printf("hello\n");
            } else if (crop == 4) {
                printf("hello\n");
            } else {
                printf(" not in range\n");
            }
        }
    }

    return 0;
}

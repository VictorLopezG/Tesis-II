#include <stdio.h>
#include <stdlib.h>

typedef struct comb{
    int ids[5];
} COMB;


int validar(COMB* regs,COMB c, int n_reg){
    //printf("%d\n",n_reg);
    for(int i=0;i<n_reg;i++){
        int iguales=0;
        for(int j=0;j<5;j++){
            for(int k=0;k<5;k++){
                if(c.ids[j]==regs[i].ids[k]){
                    iguales++;
                    break;
                }
            }
            if(iguales>3)
                return 0;
        }
    }
    return 1;
}

int registrar(COMB* regs, COMB c, int *n_reg){
    int val=validar(regs,c,*n_reg);
    if(val){
        regs[*n_reg]=c;
        printf("%d ",*n_reg);
        *n_reg=*n_reg+1;
        printf("%d\n",*n_reg);
        return 1;
    }
    return 0;
}


int main(int argc, char* argv[])
{
    COMB *base=NULL;
    COMB *regs=NULL;
    int n_reg=0;
    int cant=atoi(argv[1]), k=0;
    int inicio=0;
    if(argc>2)
        inicio =atoi(argv[2]);   
    char *registro="validas.txt";
    char *path = "Combinatoria.txt";

    base=(COMB*)malloc(sizeof(COMB)*cant);
    regs=(COMB*)malloc(sizeof(COMB)*cant);

    if(base==NULL||regs==NULL){
        printf("Error de memoria\n");
        return 1;
    }

    FILE *registradas=fopen(registro,"r");
    
    if(registradas==NULL){
        printf("Error al abrir el archivo\n");
        return 1;
    }

    while(!feof(registradas)){
        COMB c;
        char s[15];
        fscanf(registradas,"%s\n",s);
        //printf("%s\n",s);
        for(int i=0;i<5;i++){
            int j=i*3;
            char sub[]={s[j],s[j+1],s[j+2],'\0'};
            int val=atoi(sub);
            c.ids[i]=val;
            //printf("%c %c %c\n",s[j],s[j+1],s[j+2]);
        }
        regs[k]=c;
        k++;
    }
    fclose(registradas);

    FILE *arch = fopen(path, "r");
    
    if(arch==NULL){
        printf("Error al abrir el archivo\n");
        return 1;
    }

    
    while(!feof(arch)&&k<cant){
        COMB c;
        char s[15];
        fscanf(arch,"%s\n",s);
        //printf("%s\n",s);
        for(int i=0;i<5;i++){
            int j=i*3;
            char sub[]={s[j],s[j+1],s[j+2],'\0'};
            int val=atoi(sub);
            c.ids[i]=val;
            //printf("%c %c %c\n",s[j],s[j+1],s[j+2]);
        }
        base[k]=c;
        k++;
    }

    printf("%d Combinaciones leidas.\n",k);
    fclose(arch);
    
    FILE *validas=fopen(registro,"a");
    
    for(int i=inicio;i<k;i++){
        int r=registrar(regs,base[i],&n_reg);
        if(i%1000==0){
            printf("%d combinaciones registradas\n",i);
            //printf("%d %d %d %d %d\n",base[i].ids[0],base[i].ids[1],base[i].ids[2],base[i].ids[3],base[i].ids[4]);
        }
        if(r){
            for(int j=0;j<5;j++){
                if(regs[n_reg-1].ids[j]<10){
                    fprintf(arch,"00%d",regs[n_reg-1].ids[j]);
                    continue;    
                }
                if(regs[n_reg-1].ids[j]<100){
                    fprintf(arch,"0%d",regs[n_reg-1].ids[j]);
                }
                if(regs[n_reg-1].ids[j]>=100){
                    fprintf(arch,"%d",regs[n_reg-1].ids[j]);
                }
            }
            fprintf(validas,"\n");
        }//printf("%d %d %d %d %d\n",base[i].ids[0],base[i].ids[1],base[i].ids[2],base[i].ids[3],base[i].ids[4]);
    }
    fclose(validas);
    return 0;
}
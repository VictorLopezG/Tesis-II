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
            if(iguales>3){
                //printf("%d %d %d %d %d\n%d %d %d %d %d\n",c.ids[0],c.ids[1],c.ids[2],c.ids[3],c.ids[4],regs[i].ids[0],regs[i].ids[1],regs[i].ids[2],regs[i].ids[3],regs[i].ids[4]);
                return 0;
            }
        }
    }
    return 1;
}

int countLines(char* path){
    FILE *arch=fopen(path,"r");
    int i=0;
    char buff[15];
    if(arch==NULL) return -1;
    while(!feof(arch)){
        fscanf(arch,"%s\n",buff);
        i++;
    }
    fclose(arch);
    return i;
}

int registrar(COMB* regs, COMB c, int *n_reg){
    int val=validar(regs,c,*n_reg);
    if(val!=0){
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
    int lines=countLines(path);
    printf("lines:%d\n",lines);
    base=(COMB*)malloc(sizeof(COMB)*lines);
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
        regs[n_reg]=c;
        n_reg++;
    }
    fclose(registradas);

    FILE *arch = fopen(path, "r");
    
    if(arch==NULL){
        printf("Error al abrir el archivo\n");
        return 1;
    }

    
    while(!feof(arch)){
        COMB c;
        char s[15];
        fscanf(arch,"%s\n",s);
        //printf("%s\n",s);
        for(int i=0;i<5;i++){
            int j=i*3;
            char sub[]={s[j],s[j+1],s[j+2],'\0'};
            int val=atoi(sub);
            c.ids[i]=val;
            //printf("%c %c %c--%d\n",s[j],s[j+1],s[j+2],val);
        }
        //printf("%d\n",k);
        base[k]=c;
        k++;
    }

    printf("%d Combinaciones leidas.\n",k);
    fclose(arch);
    
    FILE *validas=fopen(registro,"a");
    if(validas==NULL){
        printf("Error al abrir el archivo\n");
        return 1;
    }
    
    for(int i=inicio;(i<k&&n_reg<cant);i++){
        if(i%1000==0&&i!=0){
            printf("%d combinaciones registradas\n",i);
            //printf("%d %d %d %d %d\n",base[i].ids[0],base[i].ids[1],base[i].ids[2],base[i].ids[3],base[i].ids[4]);
        }
        int r=registrar(regs,base[i],&n_reg);
        //printf("n_reg: %d\n",n_reg);
        if(r!=0){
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
    printf("Finalizando\n");
    fclose(validas);
    return 0;
}
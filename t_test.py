from scipy.stats import ttest_ind
from os import path

gaborResC=[]
dctResC=[]
dwtResC=[]
pcaResC=[]

fields=["Cluster_T","Accuracy","Silhouette_score"]

f= open("results/108/results.txt","r")
for line in f:
    if line.__contains__("Cluster_type"):
        continue
    vars=line.split()
    match vars[1]:
        case 'pca':
            pcaResC.append((vars[0],float(vars[2]),float(vars[7])))
        case 'dct':
            dctResC.append((vars[0],float(vars[2]),float(vars[7])))
        case 'dwt':
            dwtResC.append((vars[0],float(vars[2]),float(vars[7])))
        case 'gabor':
            gaborResC.append((vars[0],float(vars[2]),float(vars[7])))
f.close()

gaborResC.sort()
dctResC.sort()
dwtResC.sort()
pcaResC.sort()

r=open("t_test_results.txt","w")
r.write(f"Set campo cod pvalue statistic df\n")

cods=['PCA','SVD','MI_PCR','IrisSint']
for cod in cods:
    
    gaborRes=[]
    dctRes=[]
    dwtRes=[]
    pcaRes=[]
    
    f= open(f"results/108/results_{cod}.txt","r")
    for line in f:
        if line.__contains__("Cluster_type"):
            continue
        vars=line.split()
        match vars[1]:
            case 'pca':
                pcaRes.append((vars[0],float(vars[2]),float(vars[6]),float(vars[7])))
            case 'dct':
                dctRes.append((vars[0],float(vars[2]),float(vars[6]),float(vars[7])))
            case 'dwt':
                dwtRes.append((vars[0],float(vars[2]),float(vars[6]),float(vars[7])))
            case 'gabor':
                gaborRes.append((vars[0],float(vars[2]),float(vars[6]),float(vars[7])))
    f.close()

    gaborRes.sort()
    dctRes.sort()
    dwtRes.sort()
    pcaRes.sort()

    print(f"Conjunto:{cod}")

    print("Coodificacion dct")
    for i in range(1,3):
        a=[]
        b=[]

        print(f"ttest de {fields[i]}")
        
        for x in dctResC: a.append(x[i])
        for x in dctRes: b.append(x[i])

        test= ttest_ind(a,b)
        r.write(f"{cod} {fields[i]} dct {test.pvalue} {test.statistic} {test.df}\n")
        print(f"pvalue:{test.pvalue}, statistic:{test.statistic}, df:{test.df}\n")

    print("Coodificacion gabor")
    for i in range(1,3):
        a=[]
        b=[]

        print(f"ttest de {fields[i]}")
        
        for x in gaborResC: a.append(x[i])
        for x in gaborRes: b.append(x[i])

        test= ttest_ind(a,b)
        r.write(f"{cod} {fields[i]} gabor {test.pvalue} {test.statistic} {test.df}\n")
        print(f"pvalue:{test.pvalue}, statistic:{test.statistic}, df:{test.df}\n")

    print("Coodificacion dwt")
    for i in range(1,3):
        a=[]
        b=[]

        print(f"ttest de {fields[i]}")

        for x in dwtResC: a.append(x[i])
        for x in dwtRes: b.append(x[i])

        test= ttest_ind(a,b)
        r.write(f"{cod} {fields[i]} dwt {test.pvalue} {test.statistic} {test.df}\n")
        print(f"pvalue:{test.pvalue}, statistic:{test.statistic}, df:{test.df}\n")

    print(f"Codificacion pca")
    for i in range(1,3):
        a=[]
        b=[]

        print(f"ttest de {fields[i]}")
        
        for x in pcaResC: a.append(x[i])
        for x in pcaRes: b.append(x[i])

        test= ttest_ind(a,b)
        r.write(f"{cod} {fields[i]} pca {test.pvalue} {test.statistic} {test.df}\n")
        print(f"pvalue:{test.pvalue}, statistic:{test.statistic}, df:{test.df}\n")
r.close()
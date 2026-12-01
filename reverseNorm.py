from Segmentacion.normalize import rubber_sheet_inverse
from os import listdir,path
from cv2 import imread,imwrite
from multiprocessing import Process

def reverseNorm(basePath:str, synt:str):
    ims=listdir(path.join(basePath,synt))
    for i in ims:
        im= imread(path.join(basePath,synt,i),0)
        im=rubber_sheet_inverse(im,39,103)
        imwrite(path.join(basePath,"Circs",synt,i),im)

basePath="imputedImgs"
synths=['PCA','SVD','MI_PCR','IrisSint']

hilos=[]


for synt in synths:
    p=Process(target=reverseNorm,args=(basePath,synt))
    p.start()
    hilos.append(p)
for h in hilos:
    h.join()

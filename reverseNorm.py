from Segmentacion.normalize import rubber_sheet_inverse
from os import listdir,path
from cv2 import imread,imwrite,imshow,waitKey

basePath="imputedImgs"
synths=['PCA','SVD','MI_PCR','IrisSint']

for synt in synths:
    ims=listdir(path.join(basePath,synt))
    for i in ims:
        im= imread(path.join(basePath,synt,i),0)
        im=rubber_sheet_inverse(im,39,103)
        imwrite(path.join(basePath,"Circs",synt,i),im)
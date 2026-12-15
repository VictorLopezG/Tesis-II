import os.path
from cv2 import imread,resize
from scipy.io import savemat
from Codificacion.process import process_iris,process_norm_iris
from sklearn.cluster import KMeans,BisectingKMeans,AgglomerativeClustering
from sklearn.cluster._hdbscan.hdbscan import HDBSCAN
from time import time
import numpy as np
from Codificacion.metrics import euclideanDistance
thresholds={'pca':0.009,'dct':0.03,'gabor':0.38,'gaborE':0.0025,'dwt':0.0008}
#thresholds={'pca':0.009,'dct':15.25,'gabor':0.45,'gaborE':0.0025,'dwt':0.001805}

def calcCentroid(cluster:list):
    """Calcular el centroide de un cluster"""
    suma=np.zeros(cluster[0].shape)
    for entry in cluster:
        suma+=entry/len(cluster)
    return suma


def register(im:str,cod:str,id:str, norm:bool=False):
    img = imread(im, 0)
    if norm:
        temp,mask=process_norm_iris(img,cod)
    else:
        temp,mask=process_iris(img,cod)

    out_file = os.path.join(f'Templates/{cod}', f"{os.path.basename(im)[0:-4]}.mat")
    savemat(out_file, mdict={'id': id, 'template': temp, 'mask': mask})

def searchCents(im:str,cod:str,clusters:KMeans|BisectingKMeans,table:list, metric,norm:bool=False):
    """Busqueda en clusteres formados con algoritmos basados en centroides
        im: ruta a la imagen
        cod: codificacion que se uilizo en los clusteres
        clusters: clusteres formados
        table: tabla en que se relaciona cada plantilla con su respectivo cluster e id
        metric: funcion de distancia para las comparaciones
    """
    ini=time()
    img=imread(im,0)
    if img is None :return 'Imagen no valida',time()-ini
    if norm:
        temp,mask=process_norm_iris(img,cod)
    else:
        temp,mask=process_iris(img,cod)
    #identificar cluster en que deberia encontrarse
    #idx=clusters.predict([temp.flatten()])
    
    dists=[]
    for ind in range(len(clusters.cluster_centers_)):
        d=euclideanDistance(clusters.cluster_centers_[ind],temp)
        dists.append((d,ind))
        #print(temp,clusters.cluster_centers_[ind])
    dists.sort(key= lambda x:x[0])
    #comparar con el cluster
    k=len(clusters.cluster_centers_)//5
    if k<3:
        k=3

    dists=dists[:k]
    idxs=[]
    for di in dists: idxs.append(di[1])
    comps=0
    for i in idxs:
        for ind in range(len(table)):
            if table[ind][0]>i: break
            if table[ind][0] == i:
                d=metric(temp,table[ind][2])
                comps=comps+1
                if d<=thresholds[cod]:
                    return table[ind][1],os.path.basename(im)[0:-4],d,time()-ini,comps
    return '-1',os.path.basename(im)[0:-4],d,time()-ini,comps

def searchTree(im:str,cod:str,clusters:AgglomerativeClustering,table:list, metric,norm:bool=False):
    """Busqueda en clusteres formados con algoritmos basados en centroides
        im: ruta a la imagen
        cod: codificacion que se uilizo en los clusteres
        clusters: clusteres formados
        table: tabla en que se relaciona cada plantilla con su respectivo cluster e id
        metric: funcion de distancia para las comparaciones
    """
    ini=time()
    img=imread(im,0)
    if img is None :return 'Imagen no valida',time()-ini
    if norm:
        temp,mask=process_norm_iris(img,cod)
    else:
        temp,mask=process_iris(img,cod)
    
    #calcular centriodes
    dists=[]
    for i in range(clusters.n_clusters_):
        cluster=[]
        for entry in table:
            if entry[0]==i:
                cluster.append(entry[2])
        cent=calcCentroid(cluster)
        d=metric(cent,temp)
        dists.append((d,i))

    dists.sort(key= lambda x:x[0])

    k=clusters.n_clusters_//5
    if k<3:
        k=3
    
    dists=dists[:k]
    idxs=[]
    for di in dists: idxs.append(di[1])
    
    if cod=='gabor': cod='gaborE'
    comps=0
    #buscar dentro de los clusteres mas cercanos en orden
    for i in idxs:
        for ind in range(len(table)):
            if table[ind][0]>i: break
            if table[ind][0]==i:
                d=metric(temp,table[ind][2])
                comps=comps+1
                if d<=thresholds[cod]:
                    return table[ind][1],os.path.basename(im)[0:-4],d,time()-ini,comps
    return '-1',os.path.basename(im)[0:-4],-1,time()-ini,comps


def searchSCAN(im:str,cod:str,db:HDBSCAN,table:list,metric,norm:bool=False):
    ini=time()
    img=imread(im,0)
    if img is None :return 'Imagen no valida',time()-ini
    #codificar
    if norm:
        temp,mask=process_norm_iris(img,cod)
    else:
        temp,mask=process_iris(img,cod)
    dists=[]
    for ind in range(len(db.centroids_)):
        d=metric(db.centroids_[ind],temp)
        dists.append((d,ind))
    #print(idx)
    dists.sort(key= lambda x:x[0])
        #comparar con el cluster
    k=len(db.centroids_)//5
    if k<3:
        k=3
    
    dists=dists[:k]
    idxs=[]
    for di in dists: idxs.append(di[1])
    #comparar con el cluster
    
    comps=0
    for i in idxs:
        for ind in range(len(table)):
            if table[ind][0]>i: break
            if table[ind][0]==i:
                d=metric(temp,table[ind][2])
                comps=comps+1
                if d<=thresholds[cod]:
                    return table[ind][1],os.path.basename(im)[0:-4],d,time()-ini,comps
    
    #Buscar dentro de los outliers si no se encuentra en los principales
    for ind in range(len(table)):
        if table[ind][0]==-1:
            d=metric(temp,table[ind][2])
            #print(d)
            comps=comps+1
            if d<=thresholds[cod]:
                return table[ind][1],os.path.basename(im)[0:-4],d,time()-ini,comps
        else:
            break

    return '-1',os.path.basename(im)[0:-4],-1,time()-ini,comps+1
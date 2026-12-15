from scipy.io import loadmat
from sklearn.cluster import KMeans, BisectingKMeans, AgglomerativeClustering
from sklearn.cluster._hdbscan.hdbscan import HDBSCAN
from Codificacion.register import register, searchCents, searchTree,searchSCAN
from os import path,listdir,remove,getenv
from Codificacion.metrics import euclideanDistance,hammingDistance
from sklearn.metrics import silhouette_score,adjusted_rand_score#solo para casia
from metrics import precision_score,recall_score,accuracy_score,f1_score,check
import numpy as np
#"k-means",,"b-means","avg","ward","hdbscan",'k-means''dct','gabor','dwt','pca'
cods=['gabor']
clsts=["avg","hdbscan"]

def joinTable(clusters:HDBSCAN|BisectingKMeans|KMeans|AgglomerativeClustering,ids:list,temps:list):
	"""Crea una tabla de indices bsada en las etiquetas obtenidas del algortimo de clustering"""
	table=[]
	for ind in range(len(ids)):
		table.append([clusters.labels_[ind],ids[ind],temps[ind]])
		#print(clusters.labels_[ind],ids[ind])
	table.sort(key= lambda x:x[0])
	return table

def registerDir(dir:str,code:str, overwrite:bool=False):
	"""
	Registra 1 de las imagenes de cada individuo y retorna el path de cada imagen registrada
	"""
	print(f"Registrando con codificacion {code}")
	ids=listdir(dir)
	paths=[]
	y_true=[]
	registered=listdir(path.join("Templates",COD))
	if overwrite:
			for r in registered: remove(path.join("Templates",code,r))
	for i in ids:
		ims=listdir(f"{dir}/{i}/")
		paths.append(f"{dir}/{i}/{ims[0]}")
		y_true.append(i)
		if overwrite or (ims[0][:-4]+'.mat' not in registered):
			register(f"{dir}/{i}/{ims[0]}",code,i)
	return paths,y_true

def getTemplates(cod:str):
	entrys=listdir(path.join("Templates",cod))
	
	temps=[]
	ids=[]
	
	for temp in entrys:
		template=loadmat(path.join("Templates",cod,temp))
		ids.append(''.join(template['id']))
		temps.append(template['template'].flatten())
	return temps,ids

def test(COD:str,CLST:str,dir:str):
	dist=euclideanDistance
	if COD=='gabor':
		dist=hammingDistance
		#leer imagenes
	regs,y_true =registerDir(dir,COD)
		#leer plantillas
	print("Leyendo plantillas...")
	
	temps,ids=getTemplates(COD)
	cant=len(temps)
	t_scores=[]	
	preds=[]
	#crear clusters
	print(f"Generando clusteres {CLST}...")
	n_clust=cant//5
	match CLST:
		case 'k-means':
			clusters=KMeans(n_clusters=n_clust,random_state=0).fit(temps)
			table=joinTable(clusters,ids,temps)
			print("Evaluando...")
			for r in regs:
				#print(r)
				id,im,dis,time,comps=searchCents(r,COD,clusters,table,dist)
				t_scores.append(time)
				preds.append(id)
			sil=silhouette_score(temps,clusters.labels_)

		case 'b-means':
			clusters=BisectingKMeans(n_clusters=n_clust,random_state=0).fit(temps)
			table=joinTable(clusters,ids,temps)
			print("Evaluando...")
			for r in regs:
				id,im,dis,time,comps=searchCents(r,COD,clusters,table,dist)
				t_scores.append(time)
				preds.append(id)
			sil=silhouette_score(temps,clusters.labels_)

		case 'k-means++':
			clusters=KMeans(n_clusters=n_clust,random_state=0,init='k-means++').fit(temps)
			table=joinTable(clusters,ids,temps)
			print("Evaluando...")
			for r in regs:
				id,im,dis,time,comps=searchCents(r,COD,clusters,table,dist)
				t_scores.append(time)
				preds.append(id)
			sil=silhouette_score(temps,clusters.labels_)
		
		case 'ward':
			tree=AgglomerativeClustering(n_clusters=n_clust,linkage='ward').fit(temps)
			table=joinTable(tree,ids,temps)
			print("Evaluando...")
			for r in regs:
				id,im,dis,time,comps=searchTree(r,COD,tree,table,euclideanDistance)
				t_scores.append(time)
				preds.append(id)
			sil=silhouette_score(temps,tree.labels_)

		case 'avg':
			tree=AgglomerativeClustering(n_clusters=n_clust,linkage='average').fit(temps)
			table=joinTable(tree,ids,temps)
			print("Evaluando...")
			for r in regs:
				id,im,dis,time,comps=searchTree(r,COD,tree,table,euclideanDistance)
				t_scores.append(time)
				preds.append(id)
			sil=silhouette_score(temps,tree.labels_)
			
		case 'hdbscan':
			db=HDBSCAN(min_cluster_size=3,max_cluster_size=n_clust, store_centers='centroid',copy=False,allow_single_cluster=False).fit(temps)
			table= joinTable(db,ids,temps)
			print("Evaluando...")
			for r in regs:
				id,im,dis,time,comps=searchSCAN(r,COD,db,table,dist)
				t_scores.append(time)
				preds.append(id)
			ll=1
			for l in db.labels_:
				if l!=-1:
					ll=ll+1
					break
			if ll>1:
				sil=silhouette_score(temps,db.labels_)
			else:
				sil=-1
	avg_t=np.sum(t_scores)/len(t_scores)
	return y_true,preds,sil,avg_t

if __name__=='__main__':

	dir="CASIA/TEST"
	
	with open(f"results/results1.txt", "w") as f:
		f.write(f"Cluster_type\tCod\tAcc\tPres\tF1\tRec\tAvgT\tSil\n")
		f.close()
	
	for COD in cods:
		print(f"Registrando CASIA con {COD}")
		registerDir(dir,COD,False)

		for CLST in clsts:					
			y_true,preds,sil,avg_t=test(COD,CLST,dir)
			tp,fp,tn,fn=check(y_true=y_true,y_pred=preds)
			acc=accuracy_score(tp,tn,fp,fn)
			pres=precision_score(tp,fp)
			rec=recall_score(tp,fn)
			f1=f1_score(pres,rec)
			print(f"Resultados de CASIA con codificacion {COD} indexado con {CLST}")
			print(f"Acc:{acc}, Pre:{pres}, F1:{f1} \nRec:{rec} TR:{avg_t}, SS:{sil}")
			f=open(f"results/results1.txt", "a")
			f.write("{:}\t{:}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\n".format(CLST,COD,acc,pres,f1,rec,avg_t,sil))
			f.close()
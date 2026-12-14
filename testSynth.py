import requests
from dotenv import load_dotenv
from scipy.io import loadmat
from sklearn.cluster import KMeans, BisectingKMeans, AgglomerativeClustering
from sklearn.cluster._hdbscan.hdbscan import HDBSCAN
from Codificacion.register import register, searchCents, searchTree,searchSCAN
from os import path,listdir,remove,getenv
from Codificacion.metrics import euclideanDistance,hammingDistance
from metrics import precision_score,recall_score,accuracy_score,f1_score,check
from sklearn.metrics import silhouette_score
import numpy as np
from scipy.stats import ttest_ind #ttestindicator
#"k-means","k-means++","b-means","avg","ward"
#'PCA','SVD','MI_PCR','IrisSint'
cods=['pca','gabor','dct','dwt']
clsts=["k-means","k-means++","b-means","avg","ward","hdbscan"]
synths=['IrisSint']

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
	if overwrite:
			for r in registered: remove(path.join("Templates",code,r))
	registered=listdir(path.join("Templates",COD))
	for i in ids:
		ims=listdir(f"{dir}/{i}/")
		paths.append(f"{dir}/{i}/{ims[0]}")
		y_true.append(i)
		if ims[0][:-4]+'.mat' not in registered:
			register(f"{dir}/{i}/{ims[0]}",code,i)
	return paths,y_true

def registerSynth(dir:str,code:str,overwrite=False,norm:bool=False,cant:int=-1):
	"""
	Registra las imagenes sinteticas y retorna el path de cada imagen registrada y su id
	""" 
	ids=listdir(dir)
	paths=[]
	y_true=[]
	registered=listdir(path.join("Templates",code))
	if overwrite:
		for r in registered: remove(path.join("Templates",code,r))
	k=0
	for i in ids:
		if k==cant:
			break
		paths.append(f"{dir}/{i}")
		y_true.append(i[:-4])
		if i[:-4]+'.mat' not in registered or overwrite:
			register(f"{dir}/{i}",code,i[:-4],norm)
		k=k+1
	#print(k)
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

def test(COD:str,CLST:str,IMP:str,norm:bool=False,cant:int=-1):
	dist=euclideanDistance
	if COD=='gabor':
		dist=hammingDistance
		#leer imagenes
	regs,y_true =registerSynth(f"imputedImgs/{IMP}",COD,norm=norm,cant=cant)
		#leer plantillas
	print("Leyendo plantillas...")
	
	temps,ids=getTemplates(COD)

	t_scores=[]	
	preds=[]
	#crear clusters
	print(f"Generando clusteres {CLST}...")
	n_clusters=cant//5
	match CLST:
		case 'k-means':
			clusters=KMeans(n_clusters=n_clusters,random_state=0).fit(temps)
			table=joinTable(clusters,ids,temps)
			print("Evaluando...")
			for r in regs:
				#print(r)
				id,im,dis,time,comps=searchCents(r,COD,clusters,table,dist,norm)
				t_scores.append(time)
				preds.append(id)
			sil=silhouette_score(temps,clusters.labels_)

		case 'b-means':
			clusters=BisectingKMeans(n_clusters=n_clusters,random_state=0).fit(temps)
			table=joinTable(clusters,ids,temps)
			print("Evaluando...")
			for r in regs:
				id,im,dis,time,comps=searchCents(r,COD,clusters,table,dist,norm)
				t_scores.append(time)
				preds.append(id)
			sil=silhouette_score(temps,clusters.labels_)

		case 'k-means++':
			clusters=KMeans(n_clusters=n_clusters,random_state=0,init='k-means++').fit(temps)
			table=joinTable(clusters,ids,temps)
			print("Evaluando...")
			for r in regs:
				id,im,dis,time,comps=searchCents(r,COD,clusters,table,dist,norm)
				t_scores.append(time)
				preds.append(id)
			sil=silhouette_score(temps,clusters.labels_)
		
		case 'ward':
			tree=AgglomerativeClustering(n_clusters=n_clusters,linkage='ward').fit(temps)
			table=joinTable(tree,ids,temps)
			print("Evaluando...")
			for r in regs:
				id,im,dis,time,comps=searchTree(r,COD,tree,table,euclideanDistance,norm)
				t_scores.append(time)
				preds.append(id)
			sil=silhouette_score(temps,tree.labels_)

		case 'avg':
			tree=AgglomerativeClustering(n_clusters=n_clusters,linkage='average').fit(temps)
			table=joinTable(tree,ids,temps)
			print("Evaluando...")
			for r in regs:
				id,im,dis,time,comps=searchTree(r,COD,tree,table,euclideanDistance,norm)
				t_scores.append(time)
				preds.append(id)
			sil=silhouette_score(temps,tree.labels_)
			
		case 'hdbscan':
			db=HDBSCAN(min_cluster_size=3,max_cluster_size=n_clusters, store_centers='centroid',copy=False,allow_single_cluster=False).fit(temps)
			table= joinTable(db,ids,temps)
			print("Evaluando...")
			for r in regs:
				id,im,dis,time,comps=searchSCAN(r,COD,db,table,dist,norm)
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
	
	cant=100#cantidad de iris a utilizar
	norm=True#las imagenes estan normalizadas o no
	load_dotenv()
	baseURl=getenv("scriptURL")
	
	for IMP in synths:
		with open(f"results/results_{IMP}_{cant}.txt", "w") as f:
			f.write(f"Cluster_type\tCod\tAcc\tPres\tF1\tRec\tAvgT\tSil\n")
			f.close()
		
		for COD in cods:
			try:
				print(f"Registrando {IMP} con {COD}")
				registerSynth(f"imputedImgs/{IMP}",COD,True,norm,cant)

				for CLST in clsts:					
						y_true,preds,sil,avg_t=test(COD,CLST,IMP,norm,cant)
						tp,fp,tn,fn=check(y_true=y_true,y_pred=preds)
						acc=accuracy_score(tp,tn,fp,fn)
						pres=precision_score(tp,fp)
						rec=recall_score(tp,fn)
						f1=f1_score(pres,rec)
						print(f"Resultados de {IMP} con codificacion {COD} indexado con {CLST}")
						print(f"Acc:{acc}, Pre:{pres}, F1:{f1} \nRec:{rec} TR:{avg_t}, SS:{sil}")
						f=open(f"results/results_{IMP}_{cant}_norm.txt", "a")
						f.write("{:}\t{:}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\n".format(CLST,COD,acc,pres,f1,rec,avg_t,sil))
						f.close()
			
			except Exception as e:
				print(e)
				url=baseURl+"?&subject=Error"+"&data="+str(e)
				requests.get(url)
				if isinstance(e,ValueError):
					break
		
		url=baseURl+"?&subject=Avance"+f"&data=Evaluacion de set {IMP} completada."
		requests.get(url)
	url=baseURl+"?&subject=Pruebas&data=Pruebas finalizadas"
	requests.get(url)

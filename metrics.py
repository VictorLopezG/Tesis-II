def check(y_true:list,y_pred:list):
    tp=0
    fp=0
    tn=0
    fn=0
    for i in range(len(y_true)):
        if y_true[i]==y_pred[i]:
            tp=tp+1
            continue
        if y_pred != y_true:
            if y_pred=='-1':
                fn=fn+1
                continue
            if y_pred !='-1':
                fp=fp+1
    return tp,fp,tn,fn

def precision_score(tp,fp):
    return tp/(tp+fp)

def recall_score(tp,fn):
    return tp/(tp+fn)

def f1_score(precision,recall):
    return (precision*recall/(precision+recall))*2

def accuracy_score(tp,tn,fp,fn):
    return (tp+tn)/(tp+tn+fp+fn)
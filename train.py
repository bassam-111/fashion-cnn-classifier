"""Train FashionCNN on FashionMNIST and write measured reports."""
import argparse, json, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from src.data import load_fashion_mnist, FashionDataset
from src.model import FashionCNN, CLASS_NAMES

def evaluate(model, loader, device):
    model.eval(); loss_sum=correct=n=0; crit=nn.CrossEntropyLoss(reduction="sum")
    preds=[]; targets=[]
    with torch.no_grad():
        for x,y in loader:
            x,y=x.to(device),y.to(device); out=model(x)
            loss_sum+=crit(out,y).item(); p=out.argmax(1)
            correct+=(p==y).sum().item(); n+=len(y)
            preds.extend(p.cpu().tolist()); targets.extend(y.cpu().tolist())
    return loss_sum/n, correct/n, np.array(preds), np.array(targets)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--epochs",type=int,default=10)
    ap.add_argument("--batch-size",type=int,default=108)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--data",default="data")
    ap.add_argument("--out",default="reports")
    args=ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(4)
    device="cpu"
    x_train,y_train,x_test,y_test=load_fashion_mnist(args.data)
    rng=np.random.default_rng(args.seed); idx=rng.permutation(len(x_train))
    val_idx, train_idx=idx[:5000], idx[5000:]
    train_ds=FashionDataset(x_train[train_idx],y_train[train_idx],train=True)
    val_ds=FashionDataset(x_train[val_idx],y_train[val_idx])
    test_ds=FashionDataset(x_test,y_test)
    train_dl=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True)
    val_dl=DataLoader(val_ds,batch_size=512)
    test_dl=DataLoader(test_ds,batch_size=512)
    model=FashionCNN(); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs)
    crit=nn.CrossEntropyLoss(label_smoothing=0.05)
    history=[]; best_val=0; best_state=None; start=time.time()
    for epoch in range(1,args.epochs+1):
        model.train(); total=correct=n=0
        for x,y in train_dl:
            opt.zero_grad(); out=model(x); loss=crit(out,y); loss.backward(); opt.step()
            total+=loss.item()*len(y); correct+=(out.argmax(1)==y).sum().item(); n+=len(y)
        sched.step()
        val_loss,val_acc,_,_=evaluate(model,val_dl,device)
        history.append({"epoch":epoch,"train_loss":total/n,"train_accuracy":correct/n,"val_loss":val_loss,"val_accuracy":val_acc})
        print(f"epoch {epoch}: train_acc={correct/n:.4f} val_acc={val_acc:.4f} val_loss={val_loss:.4f}",flush=True)
        if val_acc>best_val:
            best_val=val_acc; best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}
    if best_state: model.load_state_dict(best_state)
    test_loss,test_acc,preds,targets=evaluate(model,test_dl,device)
    elapsed=time.time()-start
    out=Path(args.out); out.mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    torch.save(model.state_dict(),"models/fashion_cnn.pt")
    # per-class metrics + confusion
    cm=np.zeros((10,10),dtype=int)
    for t,p in zip(targets,preds): cm[t,p]+=1
    per_class={}
    for i,name in enumerate(CLASS_NAMES):
        tp=cm[i,i]; fp=cm[:,i].sum()-tp; fn=cm[i].sum()-tp
        prec=tp/(tp+fp) if tp+fp else 0; rec=tp/(tp+fn) if tp+fn else 0
        f1=2*prec*rec/(prec+rec) if prec+rec else 0
        per_class[name]={"precision":float(prec),"recall":float(rec),"f1":float(f1),"support":int(cm[i].sum())}
    metrics={"dataset":"FashionMNIST (Zalando Research)","train_size":int(len(train_idx)),"val_size":int(len(val_idx)),
      "test_size":int(len(x_test)),"epochs":args.epochs,"seed":args.seed,"device":"CPU",
      "training_seconds":round(elapsed,1),"best_val_accuracy":float(best_val),
      "test_loss":float(test_loss),"test_accuracy":float(test_acc),
      "macro_f1":float(np.mean([v["f1"] for v in per_class.values()])),
      "per_class":per_class,"history":history,
      "note":"Measured on the official 10,000-image FashionMNIST test set; checkpoint selected by validation accuracy."}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    # curves
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    ep=[h["epoch"] for h in history]
    axes[0].plot(ep,[h["train_loss"] for h in history],label="train"); axes[0].plot(ep,[h["val_loss"] for h in history],label="val")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend(); axes[0].set_title("Loss")
    axes[1].plot(ep,[h["train_accuracy"] for h in history],label="train"); axes[1].plot(ep,[h["val_accuracy"] for h in history],label="val")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy"); axes[1].legend(); axes[1].set_title("Accuracy")
    fig.tight_layout(); fig.savefig(out/"training_curves.png",dpi=150); plt.close(fig)
    # confusion
    fig,ax=plt.subplots(figsize=(8,7))
    im=ax.imshow(cm,cmap="Blues"); fig.colorbar(im,ax=ax)
    ax.set_xticks(range(10),CLASS_NAMES,rotation=45,ha="left"); ax.set_yticks(range(10),CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix (test accuracy {test_acc:.3f})")
    for i in range(10):
        for j in range(10):
            if cm[i,j]>50: ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=7)
    fig.tight_layout(); fig.savefig(out/"confusion_matrix.png",dpi=150); plt.close(fig)
    # sample predictions + saliency (input-gradient magnitude)
    model.eval(); sample_idx=np.arange(12)
    fig,axes=plt.subplots(3,4,figsize=(10,8))
    for ax,i in zip(axes.flat,sample_idx):
        ax.imshow(x_test[i],cmap="gray"); ax.axis("off")
        ax.set_title(f"true {CLASS_NAMES[y_test[i]]}\npred {CLASS_NAMES[preds[i]]}",fontsize=9,
                     color="green" if preds[i]==y_test[i] else "red")
    fig.tight_layout(); fig.savefig(out/"sample_predictions.png",dpi=150); plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(10,5))
    for col,i in enumerate([0,1,2,3]):
        x=torch.from_numpy(((x_test[i].astype(np.float32)/255.0)-0.2860)/0.3530).unsqueeze(0).unsqueeze(0)
        x.requires_grad_(True); out_logits=model(x); score=out_logits[0,preds[i]]; score.backward()
        sal=x.grad[0,0].abs().detach().numpy(); sal=sal/(sal.max()+1e-8)
        axes[0,col].imshow(x_test[i],cmap="gray"); axes[0,col].axis("off"); axes[0,col].set_title(CLASS_NAMES[preds[i]],fontsize=9)
        axes[1,col].imshow(sal,cmap="hot"); axes[1,col].axis("off")
    fig.suptitle("Input-gradient saliency (top: image, bottom: saliency)")
    fig.tight_layout(); fig.savefig(out/"saliency.png",dpi=150); plt.close(fig)
    print(json.dumps({k:metrics[k] for k in ["test_accuracy","macro_f1","best_val_accuracy","training_seconds"]},indent=2))

if __name__=="__main__": main()

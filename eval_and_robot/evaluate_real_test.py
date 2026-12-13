"""Run from the project root: python eval_and_robot/evaluate_real_test.py"""
import argparse
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data_pipeline"
LABELS = list(range(8))
PROBS = [f"prob_{i}" for i in LABELS]
THRESHOLDS = {"KNN": [0.00], "MLP": [0.37, 0.83], "CNN": [0.62]}
RELEASE = "https://github.com/lucasCYH/CS441-Final-Project/releases/tag/data-real-test-v1"

def get_data():
    df = pd.read_csv(DATA / "manifest_real_test.csv")
    if (len(df) != 228 or df.image_id.nunique() != 228 or df.filepath.nunique() != 228
            or not df.split.eq("real_test").all()
            or not np.array_equal(df.label_id.value_counts().reindex(LABELS), [26,25,26,26,34,26,26,39])):
        raise ValueError("Unexpected manifest. Check the data-real-test-v1 files.")
    with np.load(DATA / "landmarks_real_test_norm.npz", allow_pickle=False) as a:
        ids = pd.Index(a["id_real_test"].astype(str))
        if not ids.is_unique or set(ids) != set(df.image_id):
            raise ValueError("Landmark IDs differ from manifest IDs.")
        order = ids.get_indexer(df.image_id)
        X, y, hand = [a[k+"_real_test"][order] for k in ("X","y","hand")]
    if (X.shape != (228,63) or not np.isfinite(X).all() or not np.array_equal(y,df.label_id)
            or hand.shape != (228,) or not np.isin(hand,[0,1]).all()):
        raise ValueError("Check landmark vectors, labels and detection flags.")
    print(f"Verified {len(df)} IDs, {df.subject_id.nunique()} subjects, {hand.sum()} hands, {(y==7).sum()} negatives.")
    return df,X,hand

def get_images(df, archive):
    paths = [ROOT / f for f in df.filepath]
    if not archive and all(p.is_file() for p in paths):
        print("Reading images from data_pipeline/images/real_test")
        return paths
    filename = "images_real_test.zip"
    choices = [Path(archive).expanduser()] if archive else [ROOT/filename, Path.home()/"Downloads"/filename, DATA/filename]
    z = next((p for p in choices if p.is_file()),None)
    if z is None:
        raise SystemExit(f"Missing RGB images. Download {filename} to Downloads from {RELEASE}\nOr use --landmarks-only for KNN and MLP.")
    print("Reading",z)
    with ZipFile(z) as f:
        files = {}
        for name in f.namelist():
            base = Path(name).name
            if base.startswith("real_") and base.endswith(".jpg") and "__MACOSX" not in name:
                if base in files:
                    raise ValueError("Duplicate image: "+base)
                files[base] = name
        missing = [p.name for p in paths if p.name not in files]
        if missing:
            raise ValueError(f"{len(missing)} missing images, starting with {missing[0]}")
        return [f.read(files[p.name]) for p in paths]

def predict(name, X, hand, images):
    if name == "CNN":
        from models_image.inference import CNNPredictor
        model = CNNPredictor()
        rows = []
        try:
            for i,src in enumerate(images,1):
                with Image.open(io.BytesIO(src) if isinstance(src,bytes) else src) as im:
                    rows.append(model.predict_proba(im.convert("RGB")))
                if i%40 == 0:
                    print(f"CNN {i}/{len(images)}",flush=True)
        finally:
            if hasattr(model,"close"):
                model.close()
    else:
        from models_landmark.inference import LandmarkPredictor
        model = LandmarkPredictor.load(ROOT/"models_landmark",model=name.lower())
        rows = [model.predict_proba(x,hand_detected=bool(ok)) for x,ok in zip(X,hand)]
    p = np.asarray(rows,dtype=float)
    if (p.shape!=(228,8) or not np.isfinite(p).all() or p.min()<0 or p.max()>1
            or not np.allclose(p.sum(1),1,atol=1e-4)):
        raise ValueError(f"{name}: expected 228 rows of eight probabilities")
    return p

def safety(y,p,t):
    pred = p.argmax(1)
    accept = (pred != 7) & (p.max(1)>=t)
    n = int(accept.sum())
    correct = int(((pred==y)&accept).sum())
    neg = y==7
    return dict(threshold=t, accepted=n, correct=correct, wrong=n-correct,
                accepted_accuracy=correct/n if n else np.nan, coverage=n/len(y),
                false_commands=int(accept[neg].sum()),FCR=accept[neg].mean())

def evaluate(df,hand,outputs,out):
    with open(ROOT/"config/labels.json") as f:
        labels=json.load(f)
    names=[labels[str(i)]["name"] for i in LABELS]
    y=df.label_id.to_numpy()
    perf,filtered=[],[]
    for model,p in outputs.items():
        pred=p.argmax(1)
        report=classification_report(y,pred,labels=LABELS,target_names=names,output_dict=True,zero_division=0)
        pd.DataFrame(report).T.to_csv(out/f"{model}_report.csv")
        avg=report["macro avg"]
        perf.append(dict(model=model,n=len(y),accuracy=(pred==y).mean(),macro_f1=avg["f1-score"],
                         macro_precision=avg["precision"],macro_recall=avg["recall"],FCR=(pred[y==7]!=7).mean()))
        details=df[["image_id","split","label_id"]].rename(columns={"label_id":"true_label"}).copy()
        details["manifest_hand_detected"]=hand
        details["predicted_label"]=pred
        details["confidence"]=p.max(1)
        details[PROBS]=p
        for t in THRESHOLDS[model]:
            tag=model+" (Demo)" if model=="MLP" and t==.83 else model
            filtered.append(dict(model=tag,**safety(y,p,t)))
            details[f"accepted_{t:.2f}"]=(pred!=7)&(p.max(1)>=t)
        details.to_csv(out/f"{model}_predictions.csv",index=False)
        fig,ax=plt.subplots(figsize=(10,8))
        ConfusionMatrixDisplay.from_predictions(y,pred,labels=LABELS,display_labels=names,
            xticks_rotation=45,cmap="Blues",ax=ax,colorbar=False)
        ax.set_title(f"{model} | Real-world test · 228 images")
        fig.tight_layout()
        fig.savefig(out/f"{model}_confusion.png",dpi=160)
        plt.close(fig)
    summary=pd.DataFrame(perf)
    for title,table in [("model_comparison",summary),("threshold_comparison",pd.DataFrame(filtered))]:
        table.to_csv(out/(title+".csv"),index=False)
        print("\n"+title)
        fmt={k:"{:.2%}".format for k in table if k in ["accuracy","macro_f1","macro_precision","macro_recall","FCR","coverage","accepted_accuracy"]}
        print(table.to_string(index=False,formatters=fmt))
    paths={n:ROOT/"models_landmark"/"validation_predictions"/f"preds_{n.lower()}.csv" for n in ("KNN","MLP")}
    paths["CNN"]=ROOT/"models_image"/"preds_cnn.csv"
    val=[]
    for n in outputs:
        v=pd.read_csv(paths[n])
        v=v[v.split=="val"]
        if len(v)!=1335 or v.image_id.nunique()!=1335:
            raise ValueError("Expected 1,335 validation samples in "+str(paths[n]))
        val.append((v[PROBS].to_numpy().argmax(1)==v.true_label.to_numpy()).mean())
    comparison=summary[["model","accuracy"]].rename(columns={"accuracy":"real_test"}).copy()
    comparison["validation"]=val
    comparison["change_pp"]=100*(comparison.real_test-comparison.validation)
    comparison.to_csv(out/"validation_vs_real.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    x=np.arange(len(val))
    for offset,values,color,label in [(-.19,val,"#285986","Validation (1,335)"),(.19,summary.accuracy,"#12927e","Real-world test (228)")]:
        bars=ax.bar(x+offset,np.array(values)*100,.36,color=color,label=label)
        ax.bar_label(bars,fmt="%.2f%%",padding=3)
    ax.set_xticks(x,list(outputs))
    ax.set_ylim(0,112)
    ax.set_ylabel("Accuracy (%)")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.08),ncol=2)
    fig.tight_layout()
    fig.savefig(out/"validation_vs_real.png",dpi=180)
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--zip",help="Path to images_real_test.zip")
    parser.add_argument("--landmarks-only",action="store_true")
    args=parser.parse_args()
    df,X,hand=get_data()
    images=None if args.landmarks_only else get_images(df,args.zip)
    models=["KNN","MLP"] if args.landmarks_only else ["KNN","MLP","CNN"]
    outputs={}
    for model in models:
        print("Running",model,flush=True)
        outputs[model]=predict(model,X,hand,images)
    out=ROOT/"eval_and_robot"/("real_test_landmarks_only" if args.landmarks_only else "real_test_results")
    out.mkdir(parents=True,exist_ok=True)
    evaluate(df,hand,outputs,out)
    print("\nSaved to",out)

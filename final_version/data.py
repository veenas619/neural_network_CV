import numpy as np
import pandas as pd
import train as t
import plot as p
import test
from sklearn.model_selection import train_test_split
df=pd.read_csv("digits_degradation_grouped-v2.csv")
Clean_Data=df[df["noise_type"]=="00_Clean"]
pixel_cols=[f"pixel{i}" for i in range(784)]
X=(Clean_Data[pixel_cols].values)/255
X_train, X_test, Y_train, Y_test = train_test_split(X, Clean_Data["label"].values, test_size=0.3, random_state=42,stratify=Clean_Data["label"].values)
Y_train=np.eye(10)[Y_train]
Y_test=np.eye(10)[Y_test]   #-> converts it into an Nx10 matrix, but for evaluation we need the label only.
y_test = np.argmax(Y_test, axis=1)
# carve a validation set out of the training part (15% of it)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, Y_train, test_size=0.15, random_state=42, stratify=Y_train)

w1,b1,w2, b2, history=t.train_neuron(X_train,y_train,alpha=0.25,rounds=75000)  
p.plot_log_likelihood(history)  
rng=np.random.default_rng(42)
corrupted=df[df["noise_type"]!="00_Clean"]
explore_idx,final_idx=[],[]
for t in sorted(corrupted["noise_type"].unique()):
  idx = rng.permutation(corrupted.index[corrupted["noise_type"] == t].to_numpy())
  print(f"{t} -> noise_type--> indices: {idx[:10]}")
  explore_idx.extend(idx[:100])                 # 100 per type to explore with
  final_idx.extend(idx[100:])  
explore = df.loc[explore_idx]
final   = df.loc[final_idx]
y_noisy=explore["label"]
X_noisy=explore[pixel_cols]/255
type_noise=explore["noise_type"].values.astype(str)
np.savez("noisy_data.npz",X=X_noisy,y=y_noisy,typen=type_noise)
np.savez("corrupted_data_locked.npz",X=final[pixel_cols].values / 255,
         y=final["label"].values, t=final["noise_type"].values.astype(str))
np.savez("model.npz", w1=w1, b1=b1, w2=w2, b2=b2, X_val=X_val,y_val=y_val)
np.savez("locked_test_set.npz",X_test=X_test, y_test=y_test)

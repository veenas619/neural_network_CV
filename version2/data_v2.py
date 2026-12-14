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
w1,b1,w2, b2, history=t.train_neuron(X_train,Y_train,alpha=0.25,rounds=50000)  
p.plot_log_likelihood(history)  
print("Training complete. Evaluating on test set...")
accuracy, avg_confidence, gap=test.evaluate(X_test,y_test,w1,b1,w2,b2)
print(f"Test Accuracy: {accuracy}")
print(f"Average Confidence: {avg_confidence}")
print(f"Gap: {gap}")
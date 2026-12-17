import os
import torch
import pandas as pd
from torch.utils.data.dataset import Dataset
from torch.utils.data.dataloader import DataLoader
from sklearn.preprocessing import LabelEncoder
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

device="cuda" if torch.cuda.is_available() else "cpu"

BASE_DIR=os.path.dirname(os.path.abspath(__file__))
data_path=os.path.join(BASE_DIR,"dry+bean+dataset","Dry_Bean_Dataset.xlsx")
df=pd.read_excel(data_path)

features=df.drop("Class",axis=1)
labels=df["Class"]

#creating label encoder to encode string labels to numerical values:
le=LabelEncoder()

#creating the dataset class:
class bean_ds(Dataset):
    def __init__(self,features,labels):
        super().__init__()
        self.features=torch.tensor(features.to_numpy()) # transforming a pandas object to numpy
        self.labels=torch.tensor(le.fit_transform(labels.to_numpy())) #transforming string labels to numerical values
    def __len__(self):
        return len(self.features)
    def __getitem__(self, index):
        return self.features[index], self.labels[index]

#dataset
ds=bean_ds(features=features,labels=labels)
#dataloader
dl=DataLoader(dataset=ds, shuffle=True,batch_size=32)

# defining the model:
class bean_gpt(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_layer=nn.Linear(in_features=16, out_features=8)
        self.output_layer=nn.Linear(in_features=8, out_features=7)
    def forward(self,x):
        h=self.hidden_layer(x) #passing x through the hidden layer
        a=F.relu(h) #applying activation function ReLU on h
        output=self.output_layer(a) 
        return output
# #test
# test=bean_gpt()
# test_dl=next(iter(dl))

# x,y=test_dl
# x32=x.to(torch.float32)
# batch=test(x32)
loss_function=nn.CrossEntropyLoss() #defining it and choosing Cross entropy loss

# loss=loss_function(batch,y) #calling it on the batch predicted by the model and labels(y)
# loss.backward() #calculates gradients that indicate how the parameters influence the loss
# #print(loss) # print the loss value


# for name,param in test.named_parameters():
#     print(name, param.data)


# optimizer=optim.SGD(test.parameters(),lr=0.01)
# optimizer.step()
# optimizer.zero_grad()

model=bean_gpt()
ds=ds
dl=dl
optimizer=optim.SGD(model.parameters(),lr=0.01)
#The traininig loop:
for i in range(5):
    loss_track=0
    for features, labels in iter(dl):
        features=features.to(torch.float32)
        prediction=model(features)
        loss=loss_function(prediction,labels)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        loss_track+=loss.item()
    average_loss=loss_track/len(dl)
    highest=torch.argmax(prediction,dim=0)

    print(f"Average loss: {average_loss}")
    print(f"Highest class probability: {highest}")


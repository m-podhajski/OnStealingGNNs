
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import random
from models import LogReg, LaGraphNetNode
from utils import process, pyg_data
import argparse
from loss import LaGraphLoss
from copy import deepcopy
from torch_geometric.utils.convert import to_scipy_sparse_matrix
from sklearn.metrics import f1_score, accuracy_score
from torch_geometric.utils import to_dense_adj, dense_to_sparse, subgraph
from tqdm import tqdm
import warnings

warnings.simplefilter("ignore")
import torch.nn.functional as F

from torch_geometric.nn import (
    GAT, 
    GATConv,
    SAGEConv,
    global_max_pool,
    global_mean_pool,
    MessagePassing,
)


class SAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))

        self.convs.append(SAGEConv(hidden_channels, out_channels))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index.to_dense().nonzero().t().contiguous())
            if i < len(self.convs) - 1:
                x = x.relu_()
                x = F.dropout(x, p=0.5, training=self.training)
        return x

    @torch.no_grad()
    def inference(self, x_all, subgraph_loader):
        pbar = tqdm(total=len(subgraph_loader.dataset) * len(self.convs))
        pbar.set_description('Evaluating')

        # Compute representations of nodes layer by layer, using *all*
        # available edges. This leads to faster computation in contrast to
        # immediately computing the final representations of each batch:
        for i, conv in enumerate(self.convs):
            xs = []
            for batch in subgraph_loader:
                x = x_all[batch.n_id.to(x_all.device)].to(device)
                x = conv(x, batch.edge_index.to(device))
                if i < len(self.convs) - 1:
                    x = x.relu_()
                xs.append(x[:batch.batch_size].cpu())
                pbar.update(batch.batch_size)
            x_all = torch.cat(xs, dim=0)
        pbar.close()
        return x_all
    

class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels, heads=8, dropout=0.2))
        self.convs.append(GATConv(hidden_channels * 8, out_channels, heads=1, dropout=0.2))
        self.activation = nn.LeakyReLU()

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x.squeeze(), edge_index.to_dense().nonzero().t().contiguous())
            if i < len(self.convs) - 1:
                x = self.activation(x)
        return x

    @torch.no_grad()
    def inference(self, x_all, subgraph_loader):
        pbar = tqdm(total=len(subgraph_loader.dataset) * len(self.convs))
        pbar.set_description('Evaluating')

        # Compute representations of nodes layer by layer, using *all*
        # available edges. This leads to faster computation in contrast to
        # immediately computing the final representations of each batch:
        for i, conv in enumerate(self.convs):
            xs = []
            for batch in subgraph_loader:
                x = x_all[batch.n_id.to(x_all.device)].to(device)
                x = conv(x, batch.edge_index.to(device))
                if i < len(self.convs) - 1:
                    x = self.activation(x)
                xs.append(x[:batch.batch_size].cpu())
                pbar.update(batch.batch_size)
            x_all = torch.cat(xs, dim=0)
        pbar.close()
        return x_all


parser = argparse.ArgumentParser("LaGraph Node Task (Inductive)")
parser.add_argument('--dataset',          type=str,           default="CS",                help='data')
parser.add_argument('--seed',             type=int,           default=1,                help='seed')
parser.add_argument('--mratio', default=0.05, type=float, help='Mask ratio')
parser.add_argument('--mstd', default=0.5, type=float, help='Mask std dev')
parser.add_argument('--mmode', default='whole', type=str, help='Mask whole or partial node')
parser.add_argument('--alpha', default=2, type=float, help='Weight of loss_inv')
parser.add_argument('--enly', default=2, type=int, help='Number of encoder layers')
parser.add_argument('--dely', default=2, type=int, help='Number of decoder layers')
parser.add_argument('--decoder', default='mlp', type=str, help='Type of decoder')
parser.add_argument('--dim_eb', default=512, type=int, help='Weight of loss_inv')
parser.add_argument('--hidden', default=512, type=int, help='Weight of loss_inv')
parser.add_argument('--nb_epochs', default=30, type=int, help='Pretrain epoch')
parser.add_argument('--lr', default=1e-3, type=float, help='Learning rate')
parser.add_argument('--interval', default=1, type=int)
parser.add_argument('--wd', default=0.0, type=float, help='Weight decay of LogReg')
parser.add_argument('--pwd', default=0.0, type=float, help='Weight decay of pretrain')
parser.add_argument('--reg_ep', default=100, type=int, help='LogReg epoch')
parser.add_argument('--feature', default=False, type=bool, help='Concatenate features to embeds')


args = parser.parse_args()

seed = args.seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

sparse = True

orig_edge_index, orig_features, labels, idxs_train, idxs_val, idxs_test = pyg_data.load(args.dataset)
edge_index = orig_edge_index
adj = to_scipy_sparse_matrix(edge_index=edge_index)
train_features = orig_features[idxs_train]
val_features = orig_features[idxs_val]
test_features  = orig_features[idxs_test]



train_edge_index = subgraph(idxs_train, orig_edge_index, relabel_nodes=True)[0]
test_edge_index = subgraph(idxs_test, orig_edge_index, relabel_nodes=True)[0]
val_edge_index = subgraph(idxs_val, orig_edge_index, relabel_nodes=True)[0]

train_adj = to_scipy_sparse_matrix(edge_index=train_edge_index, num_nodes = idxs_train.shape[0])
test_adj = to_scipy_sparse_matrix(edge_index=test_edge_index)
val_adj = to_scipy_sparse_matrix(edge_index=val_edge_index)


nb_nodes = orig_features.shape[0]  # node number
ft_size = orig_features.shape[1]   # node features dim
nb_classes = torch.max(labels).item()+1

adj = process.normalize_adj(adj + sp.eye(adj.shape[0]))
train_adj = process.normalize_adj(train_adj + sp.eye(train_adj.shape[0]))
test_adj = process.normalize_adj(test_adj + sp.eye(test_adj.shape[0]))
val_adj = process.normalize_adj(val_adj + sp.eye(val_adj.shape[0]))


if sparse:
    orig_sp_adj = process.sparse_mx_to_torch_sparse_tensor(adj)
    train_sp_adj = process.sparse_mx_to_torch_sparse_tensor(train_adj)
    test_sp_adj = process.sparse_mx_to_torch_sparse_tensor(test_adj)
    val_sp_adj = process.sparse_mx_to_torch_sparse_tensor(val_adj)
else:
    adj = (adj + sp.eye(adj.shape[0])).todense()

if not sparse:
    adj = torch.FloatTensor(adj[np.newaxis])


orig_features = torch.FloatTensor(orig_features[np.newaxis])
train_features = torch.FloatTensor(train_features[np.newaxis])
test_features = torch.FloatTensor(test_features[np.newaxis])
val_features = torch.FloatTensor(val_features[np.newaxis])

labels = torch.LongTensor(labels[np.newaxis])
idx_train = torch.LongTensor(idxs_train)
idx_val = torch.LongTensor(idxs_val)
idx_test = torch.LongTensor(idxs_test)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SAGE(ft_size, 512, nb_classes).to(device)

if torch.cuda.is_available():
    print('Using CUDA')
    model.cuda()
    orig_features = orig_features.cuda()
    train_features = train_features.cuda()
    test_features = test_features.cuda()
    if sparse:
        orig_sp_adj = orig_sp_adj.cuda()
        train_sp_adj = train_sp_adj.cuda()
        test_sp_adj = test_sp_adj.cuda()
    else:
        adj = adj.cuda()

    labels = labels.cuda()
    idx_train = idx_train.cuda()
    idx_val = idx_val.cuda()
    idx_test = idx_test.cuda()

b_xent = nn.BCEWithLogitsLoss()
xent = nn.CrossEntropyLoss()
best = 1e9
best_acc, best_std = 0, 0
best_epoch = 0


optimiser = torch.optim.Adam(model.parameters() , lr=1e-3, weight_decay=args.pwd)


for epoch in tqdm(range(1, args.nb_epochs+1), total=args.nb_epochs, desc="Epoch: ", position=0, leave=True):
    model.train()
    optimiser.zero_grad()
    logits = model(train_features, train_sp_adj).squeeze()
    train_lbls = labels[0, idx_train]
    loss = xent(logits, train_lbls)
    loss.backward()
    optimiser.step()
    print(loss.item())
    preds = torch.argmax(logits, dim=1)
    f1 = f1_score(train_lbls.cpu(), preds.cpu(), average='micro') 
    print('F1: ',f1.item() * 100)
    if epoch >= 0:
        model.eval()
        logits = model(test_features, test_sp_adj).squeeze()
        test_lbls = labels[0, idx_test]
        preds = torch.argmax(logits, dim=1)
        f1 = f1_score(test_lbls.cpu(), preds.cpu(), average='micro') 

        print('TEST F1: ',f1.item() * 100,)






        

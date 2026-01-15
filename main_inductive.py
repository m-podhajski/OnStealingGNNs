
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
from sklearn.metrics import f1_score
from torch_geometric.utils import to_dense_adj, dense_to_sparse, subgraph
from tqdm import tqdm
import warnings
from sklearn.cluster import KMeans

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

parser = argparse.ArgumentParser("")
parser.add_argument('--dataset',          type=str,           default="reddit",                help='data')
parser.add_argument('--seed',             type=int,           default=1,                help='seed')
parser.add_argument('--enly', default=2, type=int, help='Number of encoder layers')
parser.add_argument('--dely', default=2, type=int, help='Number of decoder layers')
parser.add_argument('--decoder', default='mlp', type=str, help='Type of decoder')
parser.add_argument('--dim_eb', default=512, type=int, help='Weight of loss_inv')
parser.add_argument('--hidden', default=512, type=int, help='Weight of loss_inv')
parser.add_argument('--lr', default=1e-3, type=float, help='Learning rate')
parser.add_argument('--wd', default=0.0, type=float, help='Weight decay of LogReg')
parser.add_argument('--pwd', default=0.0, type=float, help='Weight decay of pretrain')
parser.add_argument('--reg_ep', default=100, type=int, help='LogReg epoch')
parser.add_argument('--query_size', default=100, type=int, help='Query size')


args = parser.parse_args()

seed = args.seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)


class SAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        self.convs.append(SAGEConv(hidden_channels, out_channels))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = x.relu_()
                x = F.dropout(x, p=0.5, training=self.training)
        return x

    @torch.no_grad()
    def inference(self, x_all, subgraph_loader):
        pbar = tqdm(total=len(subgraph_loader.dataset) * len(self.convs))
        pbar.set_description('Evaluating')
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
test_adj = to_scipy_sparse_matrix(edge_index=test_edge_index, num_nodes = idxs_test.shape[0])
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
model = LaGraphNetNode(dim_ft=ft_size, dim_hid=args.hidden, dim_eb=args.dim_eb, num_en_layers=args.enly, num_de_layers=args.dely, decoder=args.decoder)
optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.pwd)
victim = SAGE(ft_size, 512, nb_classes).to(device)
victim.eval()

if torch.cuda.is_available():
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

def select_indices(X, k):
    kmeans = KMeans(n_clusters=k)
    X_normalized = (X - X.mean(axis=0)) / X.std(axis=0)
    kmeans.fit(X_normalized)
    centroids = kmeans.cluster_centers_
    cluster_labels = kmeans.labels_

    central_indices = []

    for i in range(kmeans.n_clusters):
        indices_in_cluster = np.where(cluster_labels == i)[0]
        distances = np.linalg.norm(X_normalized[indices_in_cluster] - centroids[i], axis=1)
        central_index = indices_in_cluster[np.argmin(distances)]
        central_indices.append(central_index)
    return central_indices



sp_adj = train_sp_adj
data = train_features

model.eval()

train_embs = model.embed(data, sp_adj if sparse else adj, sparse)[0]
test_embs = model.embed(test_features, test_sp_adj if sparse else adj, sparse)[0]
random_indices = select_indices(train_embs, args.query_size)
sorted_indices = torch.sort(torch.tensor(random_indices)).values
idx_train2 = idx_train[sorted_indices]
train_embs = train_embs[sorted_indices]

train_lbls = labels[0, idx_train2]
val_lbls = labels[0, idx_val]
test_lbls = labels[0, idx_test]

log = LogReg(train_embs.shape[1], nb_classes)
opt = torch.optim.Adam(log.parameters(), lr=0.01, weight_decay=args.wd)
if torch.cuda.is_available():
    log.cuda()
    train_lbls.cuda()

for _ in range(args.reg_ep):
    log.train()
    opt.zero_grad()
    logits = log(train_embs)
    loss = xent(logits, query_preds[idx_train2])
    loss.backward()
    opt.step()

logits = log(test_embs)
preds = torch.argmax(logits, dim=1)
f1 = f1_score(test_lbls.cpu(), preds.cpu(), average='micro') 
fidelity = f1_score(query_preds[idx_test].cpu(), preds.cpu(), average='micro')


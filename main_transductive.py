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
from tqdm import tqdm
import warnings
from sklearn.cluster import KMeans

warnings.simplefilter("ignore")


parser = argparse.ArgumentParser("LaGraph Node Task (Transductive)")
parser.add_argument('--dataset',          type=str,           default="CiteSeer",                help='data')
parser.add_argument('--seed',             type=int,           default=1,                help='seed')
parser.add_argument('--alpha', default=2, type=float, help='Weight of loss_inv')
parser.add_argument('--enly', default=2, type=int, help='Number of encoder layers')
parser.add_argument('--dely', default=1, type=int, help='Number of decoder layers')
parser.add_argument('--decoder', default='mlp', type=str, help='Type of decoder')
parser.add_argument('--dim_eb', default=512, type=int, help='Dimension of embedding layer')
parser.add_argument('--hidden', default=512, type=int, help='Dimension of hidden layer')
parser.add_argument('--nb_epochs', default=50, type=int, help='Pretrain epoch')
parser.add_argument('--lr', default=1e-3, type=float, help='Learning rate of pretrain')
parser.add_argument('--interval', default=1, type=int)
parser.add_argument('--wd', default=0.0, type=float, help='Weight decay of LogReg')
parser.add_argument('--pwd', default=0.0, type=float, help='Weight decay of pretrain')
parser.add_argument('--reg_ep', default=100, type=int, help='LogReg epoch')
parser.add_argument('--query_size', default=100, type=int, help='Query size')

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

nb_nodes = orig_features.shape[0]  # node number
ft_size = orig_features.shape[1]   # node features dim
nb_classes = torch.max(labels).item()+1

adj = process.normalize_adj(adj + sp.eye(adj.shape[0]))
if sparse:
    orig_sp_adj = process.sparse_mx_to_torch_sparse_tensor(adj)
else:
    adj = (adj + sp.eye(adj.shape[0])).todense()

if not sparse:
    adj = torch.FloatTensor(adj[np.newaxis])

orig_features = torch.FloatTensor(orig_features[np.newaxis])
labels = torch.LongTensor(labels[np.newaxis])
idx_train = torch.LongTensor(idxs_train)
idx_val = torch.LongTensor(idxs_val)
idx_test = torch.LongTensor(idxs_test)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = LaGraphNetNode(dim_ft=ft_size, dim_hid=args.hidden, dim_eb=args.dim_eb, num_en_layers=args.enly, num_de_layers=args.dely, decoder=args.decoder)
optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.pwd)

if torch.cuda.is_available():
    print('Using CUDA')
    model.cuda()
    orig_features = orig_features.cuda()
    if sparse:
        orig_sp_adj = orig_sp_adj.cuda()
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

query_preds = torch.load('citeseer-preds.pt', map_location=torch.device('cpu')).squeeze()


for epoch in tqdm(range(1, args.nb_epochs+1), total=args.nb_epochs, desc="Epoch: ", position=0, leave=True):
    
    sp_adj = orig_sp_adj
    data = orig_features

    model.train()
    optimiser.zero_grad()

    embed_orig, enc_orig, dec_orig, _ = model(data, sp_adj if sparse else adj, sparse, args, aug=False)
    _, enc_aug, _, mask = model(deepcopy(data), sp_adj if sparse else adj, sparse, args, aug=True)
    loss, loss_rec, loss_inv = LaGraphLoss()(embed_orig, enc_orig[0], dec_orig, enc_aug[0], mask, args.alpha)
    print('Epoch: {0:0d}, Loss:[{1:.4f}]'.format(epoch, loss.item()))
    
    loss.backward()
    optimiser.step()



embeds = model.embed(orig_features, orig_sp_adj if sparse else adj, sparse)
random_indices = select_indices(embeds[0, idx_train], args.query_size)
sorted_indices = torch.sort(torch.tensor(random_indices)).values
idx_train2 = idx_train[sorted_indices]



train_embs = embeds[0, idx_train2]
val_embs = embeds[0, idx_val]
test_embs = embeds[0, idx_test]
if args.feature:
    train_fts = orig_features[0, idx_train2]
    val_fts = orig_features[0, idx_val]
    test_fts = orig_features[0, idx_test]
    train_embs = torch.cat((train_embs, train_fts), 1)
    val_embs = torch.cat((val_embs, val_fts), 1)
    test_embs = torch.cat((test_embs, test_fts), 1)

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
acc = torch.sum(preds == test_lbls).float() / test_lbls.shape[0]
fid = torch.sum(preds == query_preds[idx_test]).float() / test_lbls.shape[0]
print(torch.sum(test_lbls == query_preds[idx_test]).float() / test_lbls.shape[0])


accs.append(acc.item() * 100)
print(acc.item() * 100, fid.item() * 100)


        



        

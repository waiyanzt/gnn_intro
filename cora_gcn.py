import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv

# load cora dataset
dataset = Planetoid(root="data/Planetoid", name="Cora")
data = dataset[0]

print("Dataset loaded.")
print(f"Number of graphs: {len(dataset)}")
print(f"Number of nodes: {data.num_nodes}")
print(f"Number of edges: {data.num_edges}")
print(f"Number of node features: {dataset.num_node_features}")
print(f"Number of classes: {dataset.num_classes}")
print()


# defining 2 layer GCN
class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    # GCNConv
    # ReLU
    # Dropout
    # GCNConv

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)  # aggregate from neighbors
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x


model = GCN(
    in_channels=dataset.num_node_features,
    hidden_channels=16,
    out_channels=dataset.num_classes,
)

optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)


# Training function
def train():
    model.train()
    optimizer.zero_grad()

    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])

    loss.backward()
    optimizer.step()

    return loss.item()


# Evaluation function
@torch.no_grad()
def evaluate():
    model.eval()
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)

    results = {}
    for split_name, mask in [
        ("train", data.train_mask),
        ("val", data.val_mask),
        ("test", data.test_mask),
    ]:
        correct = (pred[mask] == data.y[mask]).sum().item()
        total = int(mask.sum())
        acc = correct / total
        results[split_name] = acc

    return results


#  Training loop
for epoch in range(1, 201):
    loss = train()
    metrics = evaluate()

    if epoch % 20 == 0:
        print(
            f"Epoch {epoch:03d} | "
            f"Loss: {loss:.4f} | "
            f"Train: {metrics['train']:.4f} | "
            f"Val: {metrics['val']:.4f} | "
            f"Test: {metrics['test']:.4f}"
        )

print("\nFinal metrics:")
final_metrics = evaluate()
for k, v in final_metrics.items():
    print(f"{k}: {v:.4f}")

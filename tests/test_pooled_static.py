import torch
from lss.engineering.pooled_static import PooledStaticMLP, collate_springs, spring_graph


def test_graph_pooling_periodic_and_unordered():
    torch.manual_seed(123)
    model = PooledStaticMLP().double()
    x = torch.tensor([[.2, .3], [4.9, 2.], [1.2, .8]], dtype=torch.double, requires_grad=True)
    b = x.new_tensor([5., 4.])
    edges = torch.tensor([[0, 1, 2], [1, 2, 0]])
    k = x.new_tensor([.7, .2, .4], requires_grad=True)
    graph = spring_graph(x, b, edges, k)
    p = model(graph)
    order = torch.tensor([2, 0, 1])
    shifts = x.new_tensor([[0, 0], [1, -1], [-2, 0]])
    alt = spring_graph((x + shifts * b + .7)[order], b,
                       order.argsort()[edges.flip([0, 1])], k.flip([0]))
    torch.testing.assert_close(model(alt), p)
    small = spring_graph(x[:2], b, edges[:, :1], k[:1])
    torch.testing.assert_close(model(collate_springs([graph, small])), torch.cat([p, model(small)]))
    assert torch.autograd.gradcheck(lambda pos, stiff: model(spring_graph(pos, b, edges, stiff)), (x, k))

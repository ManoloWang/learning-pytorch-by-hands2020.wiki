# Task01：线性回归；Softmax与分类模型、多层感知

## 一、线性回归

#### 定义了解决任务的通用框架

- 生成数据集
- 使用图像等方式对数据集进行分析
- 读取数据集

```python
def data_iter(batch_size, features, labels):
    num_examples = len(features) #1.获得特征向量数据集的大小
    indices = list(range(num_examples))#2.获得下标
    random.shuffle(indices)  #3.随机打乱下标
    for i in range(0, num_examples, batch_size):#4.在（0，num_example）范围内以batch_size大小间隔选取，末端选择最短距离
        j = torch.LongTensor(indices[i: min(i + batch_size, num_examples)]) 
        # 选取batch_size大小的下标段
        yield  features.index_select(0, j), labels.index_select(0, j)
       
```

> yield的用法：返回一个生成器，好处是可以减少空间
>
> index_select() 第一个参数表示按行还是按列索引，第二个表示索引的范围。

- 初始化模型参数
- 定义模型
- 定义损失函数
- 定义优化函数
- 训练

```python
 w.grad.data.zero_()
 b.grad.data.zero_()
 此处要清零是因为下一次进行梯度下降时不能重复计算上次计算图中已经存在的梯度
```



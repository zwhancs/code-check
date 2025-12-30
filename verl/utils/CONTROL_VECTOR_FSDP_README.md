# FSDP训练中的Control Vector支持

本文档说明如何在FSDP训练过程中使用control vector，以保持与vLLM rollout的一致性。

## 功能概述

在FSDP训练过程中，control vector会被应用到模型的前向传播中，与vLLM rollout中使用的方式一致。这样可以确保训练和推理使用相同的control vector，避免偏置。

## 配置方法

在FSDP配置中添加以下参数：

```yaml
actor:
  fsdp_config:
    control_vector_path: "verl/vector/current.gguf"  # control vector文件路径
    control_vector_scale: 1.0                        # control vector的scale因子
    control_vector_normalize: true                    # 是否对control vector输出进行归一化
```

## 使用示例

### 1. 初始化时应用Control Vector

在模型初始化时，如果配置了`control_vector_path`，control vector会自动应用到actor模型的所有MLP层：

```python
# 在配置文件中设置
actor:
  fsdp_config:
    control_vector_path: "verl/vector/current.gguf"
    control_vector_scale: 1.0
```

### 2. 训练过程中更新Control Vector

在训练过程中，可以通过调用`update_control_vector`方法来更新control vector：

```python
# 在trainer中调用
worker_group.actor_rollout_ref.actor.update_control_vector(
    control_vector_path="verl/vector/current.gguf",  # 新的control vector路径
    scale_factor=1.5  # 新的scale因子
)
```

或者只更新scale（不重新加载文件）：

```python
# 只更新scale，使用当前已加载的control vector
worker_group.actor_rollout_ref.actor.update_control_vector(
    control_vector_path=None,  # 不重新加载文件
    scale_factor=1.5  # 新的scale因子
)
```

### 3. 与vLLM Rollout同步

为了保持与vLLM rollout的一致性，建议在validation step后同步更新control vector：

```python
# 在validation后，根据reward更新control vector scale
def update_control_vector_after_validation(reward, current_step):
    # 计算新的scale（与vllm_rollout_spmd.py中的逻辑一致）
    scale = calculate_scale_from_reward(reward, current_step)
    
    # 更新FSDP训练模型中的control vector
    worker_group.actor_rollout_ref.actor.update_control_vector(
        control_vector_path="verl/vector/current.gguf",
        scale_factor=scale
    )
```

## 实现细节

1. **模型修改时机**：Control vector在模型初始化后、FSDP包装前应用，确保FSDP能正确处理修改后的模型结构。

2. **MLP层替换**：所有MLP层会被替换为`MLPWithControlVector`，这是vLLM中使用的相同实现。

3. **前向传播**：在模型的前向传播中，control vector会被自动应用到MLP层的输出。

4. **动态更新**：支持在训练过程中动态更新control vector的scale或重新加载新的control vector文件。

## 注意事项

1. **文件路径**：确保control vector文件路径正确，且所有rank都能访问。

2. **Scale一致性**：建议保持FSDP训练和vLLM rollout使用相同的scale值，以避免偏置。

3. **性能影响**：应用control vector会略微增加前向传播的计算开销，但通常可以忽略。

4. **FSDP兼容性**：Control vector与FSDP完全兼容，不会影响FSDP的sharding和通信。

## 故障排查

如果遇到问题，请检查：

1. Control vector文件是否存在且可读
2. 文件格式是否正确（.gguf格式）
3. 模型架构是否匹配（control vector的层数应与模型层数一致）
4. 日志中是否有相关错误信息


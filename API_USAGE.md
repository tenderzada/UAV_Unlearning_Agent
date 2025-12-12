# OpenRouter API 调用说明

## 如何查看智能体是否调用了OpenRouter API

### 1. 运行时查看

当智能体执行指令时，如果启用了OpenRouter API，会在控制台显示：

```
[ReAct推理] 使用OpenRouter API增强推理...

[OpenRouter API调用]
  时间: 2025-01-XX XX:XX:XX
  模型: openai/gpt-3.5-turbo
  状态: success
  耗时: 0.XXX秒
  Token使用: XXX
```

### 2. 查看API调用统计

在智能体状态中会包含 `openrouter_stats` 字段，显示：

```python
status = drone.get_status()
if "openrouter_stats" in status:
    stats = status["openrouter_stats"]
    print(f"总调用次数: {stats['total_calls']}")
    print(f"成功调用: {stats['successful_calls']}")
    print(f"失败调用: {stats['failed_calls']}")
    print(f"总Token使用: {stats['total_tokens']}")
```

### 3. 查看详细调用历史

```python
from drone_agent import DroneAgent

drone = DroneAgent()
# ... 执行一些操作 ...

# 获取API客户端
client = drone.react_agent.openrouter_client

# 查看统计信息
stats = client.get_statistics()
print(stats)

# 查看最近的调用记录
recent_calls = client.get_recent_calls(limit=5)
for call in recent_calls:
    client.print_call_log(call)
```

### 4. 在交互模式中查看

运行程序后，在交互模式中输入指令，每次调用API时都会显示调用日志。

### 5. 禁用API调用

如果不想使用OpenRouter API（使用基础推理），可以：

```python
drone = DroneAgent(use_openrouter=False)
```

### 6. API调用位置

API调用发生在ReAct框架的**推理阶段**（`reason`方法），用于增强推理能力。

- 如果API可用：使用OpenRouter API生成增强的推理
- 如果API不可用或失败：回退到基础推理（不影响功能）

### 7. 检查API是否配置

```python
from openrouter_client import OpenRouterClient

client = OpenRouterClient()
if client.is_available():
    print("✓ API已配置，将用于增强推理")
else:
    print("⚠ API未配置，将使用基础推理")
```


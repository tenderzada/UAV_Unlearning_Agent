# 基于ReAct的无人机智能体Demo

这是一个基于ReAct（Reasoning + Acting）框架实现的无人机智能体Demo，展示了无人机在执行地面感知任务时如何响应人类操作员的指令，并使用Machine Unlearning方法调整图像语义分割模型。

## 功能特性

### 1. ReAct框架核心
- **推理-行动循环**：智能体通过观察、推理、行动三个步骤完成任务
- **迭代优化**：支持多轮推理和行动，逐步优化决策

### 2. 无人机智能体
- **任务执行**：模拟无人机地面感知任务
- **状态管理**：跟踪任务状态、模型状态、指令队列等
- **指令处理**：接收和处理人类操作员的实时指令

### 3. 图像语义分割模型
- **多类别检测**：支持检测人脸、人物、车辆、建筑等多种类别
- **性能模拟**：模拟模型准确率和mIoU等性能指标
- **动态调整**：支持实时调整模型配置

### 4. Machine Unlearning机制
- **类别遗忘**：将指定类别遗忘为背景类
- **性能跟踪**：记录遗忘操作对模型性能的影响
- **历史记录**：保存所有遗忘操作的详细记录

### 5. 智能指令解析
- **明确指令处理**：准确解析清晰的指令（如"不要采集人脸"）
- **模糊指令识别**：识别并处理模糊指令（如"禁止检测人和车辆"）
- **错误指令检测**：检测并拒绝错误的指令（如缺少关键信息）
- **多语言支持**：支持中英文指令

## 项目结构

```
ReAct/
├── react_agent.py          # ReAct框架核心实现
├── drone_agent.py          # 无人机智能体
├── segmentation_model.py   # 语义分割模型模拟器
├── unlearning.py           # Machine Unlearning引擎
├── instruction_parser.py   # 指令解析器
├── config.py               # 配置文件
├── main.py                 # 主程序入口
├── requirements.txt        # 依赖包
└── README.md              # 说明文档
```

## 安装和运行

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置OpenRouter API Key（可选）

**推荐方式：在配置文件中直接填写**

打开 `config.py` 文件，在文件顶部的配置区域找到 `OPENROUTER_API_KEY_HERE` 变量，直接填写您的API Key：

```python
# 在 config.py 文件中
OPENROUTER_API_KEY_HERE = "sk-or-v1-xxxxx"  # 填写您的API Key
```

**备选方式：使用环境变量**

```bash
# Windows PowerShell
$env:OPENROUTER_API_KEY="your-api-key-here"

# Linux/Mac
export OPENROUTER_API_KEY="your-api-key-here"
```

**或者在代码中动态设置：**

```python
from config import Config
Config.set_openrouter_api_key("your-api-key-here")
```

### 3. 运行Demo

```bash
python main.py
```

## 使用示例

### 基本使用

```python
from drone_agent import DroneAgent

# 创建无人机智能体
drone = DroneAgent()

# 启动任务
drone.start_mission("城市地面感知任务")

# 执行图像分割
result = drone.perform_segmentation("image_001")

# 接收人类指令
drone.receive_instruction("不要采集人脸")

# 查看状态
status = drone.get_status()
```

### 指令示例

**明确指令：**
- "不要采集人脸"
- "禁止检测车辆"
- "停止识别人物"

**模糊指令（会被识别并提示）：**
- "禁止检测人和车辆"（多个类别）
- "忽略面部特征"（同义词）

**错误指令（会被拒绝）：**
- "执行任务"（缺少动作和类别）
- "不要检测xyz"（类别不存在）

## ReAct工作流程

1. **观察（Observe）**：智能体观察当前环境状态
   - 任务状态
   - 模型配置
   - 已遗忘类别
   - 待处理指令

2. **推理（Reason）**：基于观察和上下文进行推理
   - 分析指令意图
   - 确定目标类别
   - 制定行动计划

3. **行动（Act）**：执行具体行动
   - 调用Unlearning引擎
   - 更新模型配置
   - 记录操作历史

## 技术特点

- **模块化设计**：各组件独立，易于扩展和维护
- **状态管理**：完整的状态跟踪和历史记录
- **错误处理**：完善的错误检测和处理机制
- **可扩展性**：易于添加新的类别、指令格式和功能

## 扩展建议

1. **集成真实模型**：替换模拟的语义分割模型为真实模型
2. **API集成**：使用OpenRouter API增强推理能力
3. **可视化界面**：添加Web界面或GUI
4. **持久化存储**：保存模型状态和操作历史到数据库
5. **多智能体协作**：支持多架无人机协同工作

## 注意事项

- 当前实现使用模拟数据，实际部署需要集成真实的模型和硬件
- Machine Unlearning的实现是简化版本，实际应用需要更复杂的算法
- 指令解析器支持中英文，但可能需要根据实际需求扩展

## 许可证

本项目仅供学习和研究使用。


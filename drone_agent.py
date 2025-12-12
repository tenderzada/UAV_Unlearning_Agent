"""
无人机智能体
基于ReAct框架的无人机地面感知任务执行器
"""
from typing import Dict, Any, Optional
from react_agent import ReActAgent
from segmentation_model import SegmentationModel
from unlearning import UnlearningEngine
from instruction_parser import InstructionParser, InstructionValidator
import json
import time


class DroneAgent:
    """无人机智能体"""
    
    def __init__(self, max_iterations: int = 10, use_openrouter: bool = True):
        """
        初始化无人机智能体
        
        Args:
            max_iterations: ReAct最大迭代次数
            use_openrouter: 是否使用OpenRouter API增强推理
        """
        # 初始化组件
        self.react_agent = ReActAgent(max_iterations=max_iterations, use_openrouter=use_openrouter)
        self.segmentation_model = SegmentationModel()
        self.unlearning_engine = UnlearningEngine(self.segmentation_model)
        self.instruction_parser = InstructionParser()
        self.instruction_validator = InstructionValidator(self.instruction_parser)
        
        # 状态
        self.current_task = None
        self.mission_status = "idle"  # idle, flying, processing, paused
        self.instruction_queue = []
        
    def receive_instruction(self, instruction: str) -> Dict[str, Any]:
        """
        接收人类操作员的指令
        
        Args:
            instruction: 人类指令文本
            
        Returns:
            接收和处理结果
        """
        # 解析指令
        parsed = self.instruction_parser.parse(instruction)
        validated = self.instruction_validator.validate_and_confirm(instruction)
        
        # 添加到指令队列
        instruction_record = {
            "timestamp": time.time(),
            "instruction": instruction,
            "parsed": parsed,
            "validated": validated,
            "status": "pending"
        }
        self.instruction_queue.append(instruction_record)
        
        # 如果指令有效且不需要确认，立即处理
        if validated["valid"] and not validated["requires_confirmation"]:
            process_result = self._process_instruction(instruction_record)
            return process_result
        else:
            return {
                "status": "received",
                "requires_confirmation": validated["requires_confirmation"],
                "instruction_record": instruction_record,
                "message": "指令已接收" + ("，需要确认" if validated["requires_confirmation"] else "，等待处理")
            }
    
    def _process_instruction(self, instruction_record: Dict) -> Dict[str, Any]:
        """
        处理指令（使用ReAct框架）
        
        Args:
            instruction_record: 指令记录
            
        Returns:
            处理结果
        """
        instruction = instruction_record["instruction"]
        parsed = instruction_record["parsed"]
        
        # 准备ReAct上下文
        context = {
            "instruction": instruction,
            "parsed_intent": parsed["intent"],
            "target_class": parsed["target_class"],
            "model_state": self.segmentation_model.get_model_info(),
            "mission_status": self.mission_status
        }
        
        # 观察当前状态
        observation = self._observe_environment()
        
        # 执行ReAct循环
        # 如果使用OpenRouter，打印调用日志
        if self.react_agent.use_openrouter and self.react_agent.openrouter_client:
            print("\n[ReAct推理] 使用OpenRouter API增强推理...")
        
        result = self.react_agent.step(
            observation=observation,
            context=context,
            action_callback=self._react_action_callback
        )
        
        # 显示最近的API调用记录
        if self.react_agent.use_openrouter and self.react_agent.openrouter_client:
            recent_calls = self.react_agent.openrouter_client.get_recent_calls(limit=1)
            if recent_calls:
                self.react_agent.openrouter_client.print_call_log(recent_calls[0])
        
        # 更新指令状态
        if result.get("action_result", {}).get("success", False):
            instruction_record["status"] = "completed"
        else:
            instruction_record["status"] = "failed"
        
        return {
            "status": "processed",
            "instruction_record": instruction_record,
            "react_result": result,
            "action_result": result.get("action_result", {})
        }
    
    def _observe_environment(self) -> str:
        """观察当前环境状态"""
        model_info = self.segmentation_model.get_model_info()
        observation = f"""
当前环境状态：
- 任务状态: {self.mission_status}
- 模型类别数: {model_info['active_classes']}/{model_info['total_classes']}
- 已遗忘类别: {', '.join(model_info['forgotten_classes']) if model_info['forgotten_classes'] else '无'}
- 模型性能: 准确率={model_info['performance']['accuracy']:.3f}, mIoU={model_info['performance']['mIoU']:.3f}
- 待处理指令数: {len([i for i in self.instruction_queue if i['status'] == 'pending'])}
        """
        return observation.strip()
    
    def _react_action_callback(self, reasoning: str, context: Dict) -> Dict[str, Any]:
        """
        ReAct行动回调函数
        
        Args:
            reasoning: 推理结果
            context: 上下文
            
        Returns:
            行动结果
        """
        intent = context.get("parsed_intent")
        target_class = context.get("target_class")
        
        if intent == "forget" and target_class:
            # 执行遗忘操作
            result = self.unlearning_engine.unlearn_class(target_class)
            return {
                "action": "unlearn_class",
                "target_class": target_class,
                "success": result["success"],
                "result": result,
                "message": result.get("message", "操作完成")
            }
        elif intent == "restore" and target_class:
            # 执行恢复操作
            result = self.unlearning_engine.restore_class(target_class)
            return {
                "action": "restore_class",
                "target_class": target_class,
                "success": result["success"],
                "result": result,
                "message": result.get("message", "操作完成")
            }
        else:
            return {
                "action": "unknown",
                "success": False,
                "message": "无法执行操作：意图或目标类别不明确"
            }
    
    def start_mission(self, task_description: str = "地面感知任务") -> Dict[str, Any]:
        """
        开始执行任务
        
        Args:
            task_description: 任务描述
            
        Returns:
            任务启动结果
        """
        self.current_task = {
            "description": task_description,
            "start_time": time.time(),
            "status": "active"
        }
        self.mission_status = "flying"
        
        return {
            "status": "mission_started",
            "task": self.current_task,
            "message": f"开始执行任务: {task_description}"
        }
    
    def perform_segmentation(self, image_id: str = None) -> Dict[str, Any]:
        """
        执行图像语义分割
        
        Args:
            image_id: 图像ID（可选）
            
        Returns:
            分割结果
        """
        if self.mission_status == "idle":
            return {
                "success": False,
                "error": "任务未启动，无法执行分割"
            }
        
        result = self.segmentation_model.predict(image_id)
        return {
            "success": True,
            "segmentation_result": result,
            "model_info": self.segmentation_model.get_model_info()
        }
    
    def get_status(self) -> Dict[str, Any]:
        """获取智能体状态"""
        return {
            "mission_status": self.mission_status,
            "current_task": self.current_task,
            "model_info": self.segmentation_model.get_model_info(),
            "unlearning_stats": self.unlearning_engine.get_statistics(),
            "pending_instructions": len([i for i in self.instruction_queue 
                                        if i['status'] == 'pending']),
            "total_instructions": len(self.instruction_queue)
        }
    
    def confirm_instruction(self, instruction_index: int) -> Dict[str, Any]:
        """
        确认模糊指令
        
        Args:
            instruction_index: 指令在队列中的索引
            
        Returns:
            确认结果
        """
        if 0 <= instruction_index < len(self.instruction_queue):
            instruction_record = self.instruction_queue[instruction_index]
            if instruction_record["status"] == "pending":
                return self._process_instruction(instruction_record)
            else:
                return {
                    "status": "error",
                    "message": f"指令索引 {instruction_index} 已处理或不存在"
                }
        else:
            return {
                "status": "error",
                "message": f"无效的指令索引: {instruction_index}"
            }
    
    def reset(self):
        """重置智能体状态"""
        self.react_agent.reset()
        self.instruction_queue = []
        self.current_task = None
        self.mission_status = "idle"


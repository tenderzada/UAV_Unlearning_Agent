"""
ReAct框架核心实现
结合推理(Reasoning)和行动(Acting)的智能体框架
"""
from typing import List, Dict, Any, Optional
from enum import Enum
import json

try:
    from openrouter_client import OpenRouterClient
except ImportError:
    OpenRouterClient = None


class ActionType(Enum):
    """行动类型"""
    OBSERVE = "observe"
    THINK = "think"
    ACT = "act"
    FINISH = "finish"


class ReActAgent:
    """ReAct智能体核心类"""
    
    def __init__(self, max_iterations: int = 10, use_openrouter: bool = True):
        """
        初始化ReAct智能体
        
        Args:
            max_iterations: 最大迭代次数
            use_openrouter: 是否使用OpenRouter API增强推理
        """
        self.max_iterations = max_iterations
        self.iteration_count = 0
        self.history: List[Dict[str, Any]] = []
        self.current_state = {}
        
        # 初始化OpenRouter客户端
        if use_openrouter and OpenRouterClient is not None:
            try:
                self.openrouter_client = OpenRouterClient()
                self.use_openrouter = self.openrouter_client.is_available()
            except Exception as e:
                print(f"[警告] OpenRouter客户端初始化失败: {e}")
                self.openrouter_client = None
                self.use_openrouter = False
        else:
            self.openrouter_client = None
            self.use_openrouter = False
        
    def reason(self, observation: str, context: Dict[str, Any]) -> str:
        """
        推理阶段：分析当前观察和上下文，生成推理
        
        Args:
            observation: 当前观察
            context: 上下文信息
            
        Returns:
            推理结果
        """
        # 如果启用了OpenRouter且API可用，使用API增强推理
        if self.use_openrouter and self.openrouter_client:
            try:
                enhanced_reasoning = self.openrouter_client.enhance_reasoning(observation, context)
                return enhanced_reasoning
            except Exception as e:
                # API调用失败，回退到基础推理
                print(f"[警告] OpenRouter API调用失败，使用基础推理: {e}")
        
        # 基础推理（不使用API）
        reasoning = f"观察: {observation}\n"
        reasoning += f"上下文: {json.dumps(context, ensure_ascii=False, indent=2)}\n"
        reasoning += "分析当前情况并制定行动计划..."
        
        return reasoning
    
    def act(self, action: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """
        行动阶段：执行具体行动
        
        Args:
            action: 行动名称
            parameters: 行动参数
            
        Returns:
            行动结果
        """
        result = {
            "action": action,
            "parameters": parameters,
            "status": "executed",
            "result": None
        }
        return result
    
    def observe(self, environment: Dict[str, Any]) -> str:
        """
        观察阶段：从环境中获取信息
        
        Args:
            environment: 环境状态
            
        Returns:
            观察结果描述
        """
        observation = f"环境状态: {json.dumps(environment, ensure_ascii=False, indent=2)}"
        return observation
    
    def step(self, observation: str, context: Dict[str, Any], 
             action_callback: callable) -> Dict[str, Any]:
        """
        执行一步ReAct循环：观察 -> 推理 -> 行动
        
        Args:
            observation: 当前观察
            context: 上下文信息
            action_callback: 行动回调函数
            
        Returns:
            步骤结果
        """
        if self.iteration_count >= self.max_iterations:
            return {
                "type": ActionType.FINISH.value,  # 使用.value获取枚举的字符串值
                "reason": "达到最大迭代次数",
                "history": self.history
            }
        
        self.iteration_count += 1
        
        # 推理阶段
        reasoning = self.reason(observation, context)
        
        # 行动阶段
        action_result = action_callback(reasoning, context)
        
        # 记录历史
        step_record = {
            "iteration": self.iteration_count,
            "observation": observation,
            "reasoning": reasoning,
            "action": action_result,
            "context": context
        }
        self.history.append(step_record)
        
        return {
            "type": ActionType.ACT.value,  # 使用.value获取枚举的字符串值
            "reasoning": reasoning,
            "action_result": action_result,
            "history": self.history
        }
    
    def reset(self):
        """重置智能体状态"""
        self.iteration_count = 0
        self.history = []
        self.current_state = {}


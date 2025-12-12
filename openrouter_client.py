"""
OpenRouter API客户端
用于调用OpenRouter API进行推理增强
"""
import requests
import time
from typing import Dict, Any, Optional, List
from config import Config


class OpenRouterClient:
    """OpenRouter API客户端"""
    
    def __init__(self):
        """初始化客户端"""
        self.api_key = Config.OPENROUTER_API_KEY
        self.api_url = Config.OPENROUTER_API_URL
        self.call_history: List[Dict[str, Any]] = []
        self.total_calls = 0
        self.total_tokens = 0
        
    def is_available(self) -> bool:
        """检查API是否可用"""
        return bool(self.api_key)
    
    def call_api(self, messages: List[Dict[str, str]], 
                 model: str = "openai/gpt-3.5-turbo",
                 temperature: float = 0.7,
                 max_tokens: int = 500) -> Dict[str, Any]:
        """
        调用OpenRouter API
        
        Args:
            messages: 消息列表，格式为 [{"role": "user", "content": "..."}]
            model: 模型名称
            temperature: 温度参数
            max_tokens: 最大token数
            
        Returns:
            API响应结果
        """
        if not self.is_available():
            return {
                "success": False,
                "error": "API Key未配置",
                "response": None
            }
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/your-repo",  # 可选
            "X-Title": "ReAct Drone Agent"  # 可选
        }
        
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        # 记录调用开始
        call_start_time = time.time()
        call_record = {
            "timestamp": call_start_time,
            "model": model,
            "messages": messages,
            "status": "calling",
            "response": None,
            "error": None,
            "elapsed_time": None,
            "tokens_used": 0
        }
        
        try:
            # 发送请求
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=30
            )
            
            call_record["elapsed_time"] = time.time() - call_start_time
            
            if response.status_code == 200:
                result = response.json()
                
                # 提取token使用信息
                usage = result.get("usage", {})
                tokens_used = usage.get("total_tokens", 0)
                call_record["tokens_used"] = tokens_used
                call_record["status"] = "success"
                call_record["response"] = result
                
                # 更新统计
                self.total_calls += 1
                self.total_tokens += tokens_used
                
                return {
                    "success": True,
                    "response": result,
                    "content": result.get("choices", [{}])[0].get("message", {}).get("content", ""),
                    "tokens_used": tokens_used,
                    "elapsed_time": call_record["elapsed_time"]
                }
            else:
                error_msg = f"API调用失败: {response.status_code} - {response.text}"
                call_record["status"] = "error"
                call_record["error"] = error_msg
                
                return {
                    "success": False,
                    "error": error_msg,
                    "status_code": response.status_code,
                    "response": None
                }
        
        except requests.exceptions.Timeout:
            call_record["status"] = "error"
            call_record["error"] = "请求超时"
            call_record["elapsed_time"] = time.time() - call_start_time
            return {
                "success": False,
                "error": "请求超时",
                "response": None
            }
        
        except Exception as e:
            call_record["status"] = "error"
            call_record["error"] = str(e)
            call_record["elapsed_time"] = time.time() - call_start_time
            return {
                "success": False,
                "error": str(e),
                "response": None
            }
        
        finally:
            # 记录调用历史
            self.call_history.append(call_record)
    
    def enhance_reasoning(self, observation: str, context: Dict[str, Any]) -> str:
        """
        使用OpenRouter API增强推理
        
        Args:
            observation: 当前观察
            context: 上下文信息
            
        Returns:
            增强后的推理结果
        """
        if not self.is_available():
            # 如果API不可用，返回基础推理
            return f"观察: {observation}\n分析当前情况并制定行动计划..."
        
        # 构建提示词
        system_prompt = """你是一个无人机智能体的推理模块。你的任务是分析当前情况并制定行动计划。
请基于观察和上下文信息，提供清晰的推理过程和行动建议。"""
        
        user_prompt = f"""当前观察：
{observation}

上下文信息：
{context.get('instruction', 'N/A')}
目标类别: {context.get('target_class', 'N/A')}
意图: {context.get('parsed_intent', 'N/A')}

请分析当前情况并制定行动计划。"""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # 调用API
        result = self.call_api(messages, model="openai/gpt-3.5-turbo", max_tokens=300)
        
        if result["success"]:
            return result["content"]
        else:
            # API调用失败，返回基础推理
            return f"观察: {observation}\n分析当前情况并制定行动计划...\n[API调用失败: {result.get('error', '未知错误')}]"
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取API调用统计信息"""
        successful_calls = len([c for c in self.call_history if c["status"] == "success"])
        failed_calls = len([c for c in self.call_history if c["status"] == "error"])
        
        return {
            "total_calls": self.total_calls,
            "successful_calls": successful_calls,
            "failed_calls": failed_calls,
            "total_tokens": self.total_tokens,
            "average_tokens_per_call": self.total_tokens / self.total_calls if self.total_calls > 0 else 0,
            "is_available": self.is_available(),
            "call_history_count": len(self.call_history)
        }
    
    def get_recent_calls(self, limit: int = 5) -> List[Dict[str, Any]]:
        """获取最近的API调用记录"""
        return self.call_history[-limit:] if self.call_history else []
    
    def print_call_log(self, call_record: Dict[str, Any]):
        """打印API调用日志"""
        print(f"\n[OpenRouter API调用]")
        print(f"  时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(call_record['timestamp']))}")
        print(f"  模型: {call_record['model']}")
        print(f"  状态: {call_record['status']}")
        if call_record['status'] == 'success':
            print(f"  耗时: {call_record['elapsed_time']:.3f}秒")
            print(f"  Token使用: {call_record['tokens_used']}")
        elif call_record['status'] == 'error':
            print(f"  错误: {call_record['error']}")
        print()


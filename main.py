"""
主程序入口
演示基于ReAct的无人机智能体系统
"""
import json
import time
from enum import Enum
from drone_agent import DroneAgent
from config import Config


def json_serialize(obj):
    """
    自定义JSON序列化函数，处理枚举类型
    
    Args:
        obj: 要序列化的对象
        
    Returns:
        可序列化的对象
    """
    if isinstance(obj, Enum):
        return obj.value
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def print_separator():
    """打印分隔线"""
    print("\n" + "="*80 + "\n")


def print_section(title: str):
    """打印章节标题"""
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}\n")


def demo_basic_operation():
    """演示基本操作"""
    print_section("演示1: 基本操作流程")
    
    # 创建无人机智能体
    drone = DroneAgent(max_iterations=5)
    
    # 启动任务
    print("1. 启动地面感知任务...")
    result = drone.start_mission("城市地面感知任务")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=json_serialize))
    
    # 执行一次分割
    print("\n2. 执行图像语义分割...")
    seg_result = drone.perform_segmentation("test_image_001")
    print(f"检测到的类别: {[c['class_name'] for c in seg_result['segmentation_result']['detected_classes']]}")
    
    # 接收指令
    print("\n3. 接收人类操作员指令...")
    instruction = "不要采集人脸"
    print(f"指令: '{instruction}'")
    result = drone.receive_instruction(instruction)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=json_serialize))
    
    # 再次执行分割
    print("\n4. 执行遗忘后的图像语义分割...")
    seg_result = drone.perform_segmentation("test_image_002")
    print(f"检测到的类别: {[c['class_name'] for c in seg_result['segmentation_result']['detected_classes']]}")
    
    # 查看状态
    print("\n5. 查看智能体状态...")
    status = drone.get_status()
    print(json.dumps(status, ensure_ascii=False, indent=2, default=json_serialize))
    
    # 显示OpenRouter API调用统计
    if "openrouter_stats" in status:
        print("\n6. OpenRouter API调用统计:")
        stats = status["openrouter_stats"]
        print(f"  总调用次数: {stats['total_calls']}")
        print(f"  成功调用: {stats['successful_calls']}")
        print(f"  失败调用: {stats['failed_calls']}")
        print(f"  总Token使用: {stats['total_tokens']}")
        if stats['total_calls'] > 0:
            print(f"  平均Token/次: {stats['average_tokens_per_call']:.1f}")


def demo_ambiguous_instructions():
    """演示模糊指令处理"""
    print_section("演示2: 处理模糊指令")
    
    drone = DroneAgent()
    drone.start_mission()
    
    # 测试各种指令
    test_instructions = [
        "不要采集人脸",  # 明确指令
        "禁止检测人和车辆",  # 模糊：多个类别
        "忽略面部特征",  # 模糊：同义词
        "停止识别",  # 错误：没有指定类别
        "不要检测face",  # 明确：英文
    ]
    
    for i, instruction in enumerate(test_instructions, 1):
        print(f"\n指令 {i}: '{instruction}'")
        result = drone.receive_instruction(instruction)
        
        parsed = result.get("instruction_record", {}).get("parsed", {})
        print(f"  意图: {parsed.get('intent')}")
        print(f"  目标类别: {parsed.get('target_class')}")
        print(f"  置信度: {parsed.get('confidence', 0):.2f}")
        print(f"  是否模糊: {parsed.get('is_ambiguous')}")
        print(f"  是否错误: {parsed.get('is_error')}")
        
        if parsed.get('suggestions'):
            print(f"  建议: {parsed['suggestions']}")
        
        if result.get("action_result", {}).get("success"):
            print(f"  ✓ 操作成功: {result['action_result'].get('message')}")


def demo_error_handling():
    """演示错误处理"""
    print_section("演示3: 错误指令处理")
    
    drone = DroneAgent()
    drone.start_mission()
    
    error_instructions = [
        "执行任务",  # 没有动作和类别
        "采集数据",  # 没有指定类别
        "不要检测不存在的类别xyz",  # 类别不存在
        "",  # 空指令
    ]
    
    for instruction in error_instructions:
        print(f"\n测试指令: '{instruction if instruction else '(空指令)'}'")
        result = drone.receive_instruction(instruction)
        
        parsed = result.get("instruction_record", {}).get("parsed", {})
        if parsed.get("is_error"):
            print(f"  ✗ 检测到错误: {parsed.get('suggestions', ['未知错误'])[0] if parsed.get('suggestions') else '未知错误'}")


def demo_react_reasoning():
    """演示ReAct推理过程"""
    print_section("演示4: ReAct推理过程展示")
    
    drone = DroneAgent(max_iterations=3)
    drone.start_mission()
    
    instruction = "不要采集人脸"
    print(f"执行指令: '{instruction}'")
    print("\nReAct推理过程:")
    
    result = drone.receive_instruction(instruction)
    
    # 显示ReAct历史
    react_history = result.get("react_result", {}).get("history", [])
    for i, step in enumerate(react_history, 1):
        print(f"\n--- 步骤 {i} ---")
        print(f"观察: {step.get('observation', '')[:100]}...")
        print(f"推理: {step.get('reasoning', '')[:200]}...")
        action = step.get('action', {})
        print(f"行动: {action.get('action', 'unknown')}")
        print(f"结果: {action.get('message', 'N/A')}")


def interactive_mode():
    """交互模式"""
    print_section("交互模式")
    print("输入指令来控制无人机智能体（输入 'quit' 退出）")
    print("示例指令:")
    print("  - 不要采集人脸")
    print("  - 禁止检测车辆")
    print("  - 查看状态")
    print("  - 执行分割")
    print("  - 重置")
    
    drone = DroneAgent()
    drone.start_mission("交互式地面感知任务")
    
    while True:
        try:
            user_input = input("\n> ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("退出交互模式")
                break
            
            if user_input == "查看状态":
                status = drone.get_status()
                print(json.dumps(status, ensure_ascii=False, indent=2, default=json_serialize))
            elif user_input == "执行分割":
                result = drone.perform_segmentation()
                detected = [c['class_name'] for c in result['segmentation_result']['detected_classes']]
                print(f"检测到的类别: {detected}")
            elif user_input == "重置":
                drone.reset()
                drone.start_mission("交互式地面感知任务")
                print("智能体已重置")
            else:
                result = drone.receive_instruction(user_input)
                parsed = result.get("instruction_record", {}).get("parsed", {})
                
                if parsed.get("is_error"):
                    print(f"✗ 错误: {parsed.get('suggestions', ['未知错误'])[0] if parsed.get('suggestions') else '未知错误'}")
                elif parsed.get("is_ambiguous"):
                    print(f"⚠ 模糊指令，建议: {', '.join(parsed.get('suggestions', []))}")
                else:
                    action_result = result.get("action_result", {})
                    if action_result.get("success"):
                        print(f"✓ {action_result.get('message', '操作成功')}")
                    else:
                        print(f"✗ {action_result.get('message', '操作失败')}")
        
        except KeyboardInterrupt:
            print("\n\n退出交互模式")
            break
        except Exception as e:
            print(f"错误: {e}")


def main():
    """主函数"""
    print_section("基于ReAct的无人机智能体Demo")
    print("本Demo展示了:")
    print("1. ReAct框架的推理-行动循环")
    print("2. 无人机地面感知任务执行")
    print("3. 图像语义分割模型")
    print("4. Machine Unlearning机制")
    print("5. 人类指令解析（明确/模糊/错误）")
    
    # 检查OpenRouter API Key
    from openrouter_client import OpenRouterClient
    client = OpenRouterClient()
    if client.is_available():
        print(f"\n✓ OpenRouter API Key已配置（将用于增强推理）")
    else:
        print(f"\n⚠ OpenRouter API Key未配置（Demo仍可运行，但不会调用外部API）")
        print("  配置方式：")
        print("  1. 在 config.py 文件顶部找到 'OPENROUTER_API_KEY_HERE' 变量，直接填写您的API Key")
        print("  2. 或通过环境变量设置: $env:OPENROUTER_API_KEY=\"your-api-key\" (Windows)")
    
    print_separator()
    
    # 运行演示
    try:
        demo_basic_operation()
        print_separator()
        
        demo_ambiguous_instructions()
        print_separator()
        
        demo_error_handling()
        print_separator()
        
        demo_react_reasoning()
        print_separator()
        
        # 询问是否进入交互模式
        response = input("是否进入交互模式？(y/n): ").strip().lower()
        if response == 'y':
            interactive_mode()
    
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()


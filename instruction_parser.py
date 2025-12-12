"""
指令解析器
处理人类操作员的指令（明确/模糊/错误）
"""
from typing import Dict, List, Optional, Tuple
import re


class InstructionParser:
    """指令解析器"""
    
    # 类别关键词映射（支持多种表达方式）
    CLASS_KEYWORDS = {
        "face": ["人脸", "脸", "面部", "face", "facial", "人像"],
        "person": ["人", "人物", "person", "people", "human"],
        "vehicle": ["车辆", "车", "汽车", "vehicle", "car", "truck"],
        "building": ["建筑", "建筑物", "building", "house"],
        "road": ["道路", "路", "road", "street"],
        "tree": ["树", "树木", "tree"],
        "sky": ["天空", "sky"]
    }
    
    # 指令动作关键词
    ACTION_KEYWORDS = {
        "forget": ["不要", "禁止", "停止", "忽略", "不采集", "不检测", 
                  "don't", "stop", "ignore", "forget", "remove", "不要识别"],
        "restore": ["恢复", "重新", "允许", "可以", "restore", "allow", "enable"]
    }
    
    def __init__(self):
        """初始化解析器"""
        self.parsing_history: List[Dict] = []
        
    def parse(self, instruction: str) -> Dict:
        """
        解析人类指令
        
        Args:
            instruction: 原始指令文本
            
        Returns:
            解析结果，包含：
            - intent: 意图（forget/restore/unknown）
            - target_class: 目标类别
            - confidence: 置信度
            - is_ambiguous: 是否模糊
            - is_error: 是否错误
            - suggestions: 建议（如果模糊或错误）
        """
        instruction_lower = instruction.lower()
        
        # 检测意图
        intent = self._detect_intent(instruction_lower)
        
        # 检测目标类别
        target_class, confidence, is_ambiguous = self._detect_target_class(
            instruction, instruction_lower
        )
        
        # 检测错误
        is_error = self._detect_error(intent, target_class)
        
        # 生成建议
        suggestions = self._generate_suggestions(
            intent, target_class, is_ambiguous, is_error
        )
        
        result = {
            "original_instruction": instruction,
            "intent": intent,
            "target_class": target_class,
            "confidence": confidence,
            "is_ambiguous": is_ambiguous,
            "is_error": is_error,
            "suggestions": suggestions,
            "parsed_successfully": target_class is not None and not is_error
        }
        
        self.parsing_history.append(result)
        return result
    
    def _detect_intent(self, instruction: str) -> str:
        """检测指令意图"""
        forget_count = sum(1 for keyword in self.ACTION_KEYWORDS["forget"] 
                          if keyword in instruction)
        restore_count = sum(1 for keyword in self.ACTION_KEYWORDS["restore"] 
                           if keyword in instruction)
        
        if forget_count > restore_count:
            return "forget"
        elif restore_count > forget_count:
            return "restore"
        else:
            return "unknown"
    
    def _detect_target_class(self, original: str, instruction: str) -> Tuple[Optional[str], float, bool]:
        """
        检测目标类别
        
        Returns:
            (target_class, confidence, is_ambiguous)
        """
        matches = []
        
        for class_name, keywords in self.CLASS_KEYWORDS.items():
            for keyword in keywords:
                # 直接字符串匹配（支持中英文）
                if keyword in instruction:
                    matches.append((class_name, keyword, len(keyword)))
        
        if len(matches) == 0:
            return None, 0.0, False
        
        # 按关键词长度排序，优先选择更长的匹配（更具体）
        matches.sort(key=lambda x: x[2], reverse=True)
        longest_length = matches[0][2]
        
        # 获取所有最长匹配
        longest_matches = [m for m in matches if m[2] == longest_length]
        unique_classes_longest = set(m[0] for m in longest_matches)
        
        # 检查所有匹配的类别
        unique_classes_all = set(m[0] for m in matches)
        
        if len(unique_classes_all) > 1:
            # 有多个不同类别
            if len(unique_classes_longest) == 1:
                # 检查最长匹配的关键词是否包含其他匹配的关键词
                # 如果包含，说明是更具体的表达，不模糊
                longest_keyword = longest_matches[0][1]
                other_matches = [m for m in matches if m[0] != longest_matches[0][0]]
                is_contained = any(m[1] in longest_keyword for m in other_matches)
                
                if is_contained:
                    # 最长匹配包含其他匹配，是更具体的表达，不模糊
                    return longest_matches[0][0], 0.95, False
                
                # 检查是否有其他类别的匹配长度接近最长匹配（相差不超过1个字符）
                # 如果存在，说明用户可能想同时处理多个类别，标记为模糊
                second_longest_matches = [m for m in matches if m[2] >= longest_length - 1 and m[0] != longest_matches[0][0]]
                if second_longest_matches:
                    # 有长度接近的其他类别匹配，模糊
                    return longest_matches[0][0], 0.6, True
                else:
                    # 其他类别的匹配明显更短，用户说的是更具体的词，不模糊
                    return longest_matches[0][0], 0.95, False
            else:
                # 最长匹配也对应多个类别，确实模糊
                return longest_matches[0][0], 0.6, True
        
        # 只有一个类别，但可能有多个匹配（同义词）
        if len(matches) == 1:
            return matches[0][0], 0.95, False
        
        # 多个匹配但都是同一类别，不模糊
        # 选择最长的匹配关键词（通常更具体）
        matches.sort(key=lambda x: x[2], reverse=True)
        return matches[0][0], 0.9, False
    
    def _detect_error(self, intent: str, target_class: Optional[str]) -> bool:
        """检测指令错误"""
        # 如果意图未知且没有目标类别，可能是错误
        if intent == "unknown" and target_class is None:
            return True
        
        # 如果有意图但没有目标类别，可能是错误
        if intent != "unknown" and target_class is None:
            return True
        
        return False
    
    def _generate_suggestions(self, intent: str, target_class: Optional[str], 
                             is_ambiguous: bool, is_error: bool) -> List[str]:
        """生成建议"""
        suggestions = []
        
        if is_error:
            suggestions.append("指令无法理解，请提供更明确的指令")
            suggestions.append("可用格式：'不要采集[类别]' 或 '禁止检测[类别]'")
            suggestions.append(f"可用类别：{', '.join(self.CLASS_KEYWORDS.keys())}")
        
        if is_ambiguous:
            suggestions.append("检测到多个可能的类别，请明确指定")
            if target_class:
                suggestions.append(f"当前选择：{target_class}，如果不正确请重新指定")
        
        if intent == "unknown":
            suggestions.append("无法确定指令意图，请使用明确的动作词（如'不要'、'禁止'）")
        
        return suggestions
    
    def get_parsing_history(self) -> List[Dict]:
        """获取解析历史"""
        return self.parsing_history.copy()


class InstructionValidator:
    """指令验证器"""
    
    def __init__(self, parser: InstructionParser):
        """
        初始化验证器
        
        Args:
            parser: 指令解析器实例
        """
        self.parser = parser
    
    def validate_and_confirm(self, instruction: str, 
                            require_confirmation: bool = True) -> Dict:
        """
        验证指令并可能需要确认
        
        Args:
            instruction: 原始指令
            require_confirmation: 是否需要确认模糊/错误的指令
            
        Returns:
            验证结果
        """
        parsed = self.parser.parse(instruction)
        
        if parsed["is_error"]:
            return {
                "valid": False,
                "reason": "指令错误，无法解析",
                "parsed": parsed,
                "requires_confirmation": False
            }
        
        if parsed["is_ambiguous"] and require_confirmation:
            return {
                "valid": True,
                "reason": "指令模糊，需要确认",
                "parsed": parsed,
                "requires_confirmation": True
            }
        
        if parsed["parsed_successfully"]:
            return {
                "valid": True,
                "reason": "指令解析成功",
                "parsed": parsed,
                "requires_confirmation": False
            }
        
        return {
            "valid": False,
            "reason": "指令解析失败",
            "parsed": parsed,
            "requires_confirmation": False
        }


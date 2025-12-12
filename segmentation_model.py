"""
图像语义分割模型模拟器
"""
from typing import List, Dict, Set
import random
import numpy as np


class SegmentationModel:
    """语义分割模型模拟器"""
    
    # 预定义的类别
    CLASSES = {
        "background": 0,
        "person": 1,
        "face": 2,
        "vehicle": 3,
        "building": 4,
        "road": 5,
        "tree": 6,
        "sky": 7
    }
    
    # 类别名称映射
    CLASS_NAMES = {v: k for k, v in CLASSES.items()}
    
    def __init__(self):
        """初始化模型"""
        self.classes = self.CLASSES.copy()
        self.class_names = self.CLASS_NAMES.copy()
        self.forgotten_classes: Set[str] = set()  # 已遗忘的类别
        self.performance_metrics = {
            "accuracy": 0.95,
            "mIoU": 0.88
        }
        
    def predict(self, image_id: str = None) -> Dict[str, any]:
        """
        对图像进行语义分割预测
        
        Args:
            image_id: 图像ID（可选）
            
        Returns:
            预测结果，包含检测到的类别
        """
        # 模拟预测结果
        detected_classes = []
        for class_name, class_id in self.classes.items():
            if class_name not in self.forgotten_classes:
                # 随机决定是否检测到该类
                if random.random() > 0.3:  # 70%概率检测到
                    detected_classes.append({
                        "class_name": class_name,
                        "class_id": class_id,
                        "confidence": random.uniform(0.7, 0.99),
                        "pixel_count": random.randint(100, 10000)
                    })
        
        return {
            "image_id": image_id or f"img_{random.randint(1000, 9999)}",
            "detected_classes": detected_classes,
            "model_state": {
                "total_classes": len(self.classes) - len(self.forgotten_classes),
                "forgotten_classes": list(self.forgotten_classes)
            }
        }
    
    def get_available_classes(self) -> List[str]:
        """获取当前可用的类别列表"""
        return [cls for cls in self.classes.keys() 
                if cls not in self.forgotten_classes]
    
    def forget_class(self, class_name: str) -> bool:
        """
        标记某个类别为已遗忘（将其视为背景）
        
        Args:
            class_name: 要遗忘的类别名称
            
        Returns:
            是否成功遗忘
        """
        if class_name in self.classes and class_name != "background":
            self.forgotten_classes.add(class_name)
            # 模拟性能下降
            self.performance_metrics["accuracy"] *= 0.98
            self.performance_metrics["mIoU"] *= 0.97
            return True
        return False
    
    def restore_class(self, class_name: str) -> bool:
        """
        恢复某个已遗忘的类别
        
        Args:
            class_name: 要恢复的类别名称
            
        Returns:
            是否成功恢复
        """
        if class_name in self.forgotten_classes:
            self.forgotten_classes.remove(class_name)
            # 模拟性能恢复
            self.performance_metrics["accuracy"] /= 0.98
            self.performance_metrics["mIoU"] /= 0.97
            return True
        return False
    
    def get_model_info(self) -> Dict[str, any]:
        """获取模型信息"""
        return {
            "total_classes": len(self.CLASSES),
            "active_classes": len(self.classes) - len(self.forgotten_classes),
            "forgotten_classes": list(self.forgotten_classes),
            "available_classes": self.get_available_classes(),
            "performance": self.performance_metrics.copy()
        }


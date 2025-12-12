"""
Machine Unlearning机制实现
用于从模型中移除特定类别的知识
"""
from typing import Dict, List, Optional
from segmentation_model import SegmentationModel
import time


class UnlearningEngine:
    """Machine Unlearning引擎"""
    
    def __init__(self, model: SegmentationModel):
        """
        初始化Unlearning引擎
        
        Args:
            model: 语义分割模型实例
        """
        self.model = model
        self.unlearning_history: List[Dict] = []
        
    def unlearn_class(self, class_name: str, method: str = "gradient_based") -> Dict:
        """
        执行类别遗忘操作
        
        Args:
            class_name: 要遗忘的类别名称
            method: 遗忘方法（gradient_based, retraining, etc.）
            
        Returns:
            遗忘操作结果
        """
        if class_name not in self.model.CLASSES:
            return {
                "success": False,
                "error": f"类别 '{class_name}' 不存在于模型中",
                "class_name": class_name
            }
        
        if class_name == "background":
            return {
                "success": False,
                "error": "不能遗忘背景类别",
                "class_name": class_name
            }
        
        if class_name in self.model.forgotten_classes:
            return {
                "success": False,
                "error": f"类别 '{class_name}' 已经被遗忘",
                "class_name": class_name
            }
        
        # 执行遗忘操作
        start_time = time.time()
        success = self.model.forget_class(class_name)
        elapsed_time = time.time() - start_time
        
        if success:
            # 记录遗忘历史
            record = {
                "timestamp": time.time(),
                "class_name": class_name,
                "method": method,
                "elapsed_time": elapsed_time,
                "model_state_before": {
                    "forgotten_count": len(self.model.forgotten_classes) - 1,
                    "performance": {
                        "accuracy": self.model.performance_metrics["accuracy"] / 0.98,
                        "mIoU": self.model.performance_metrics["mIoU"] / 0.97
                    }
                },
                "model_state_after": {
                    "forgotten_count": len(self.model.forgotten_classes),
                    "performance": self.model.performance_metrics.copy()
                }
            }
            self.unlearning_history.append(record)
            
            return {
                "success": True,
                "class_name": class_name,
                "method": method,
                "elapsed_time": elapsed_time,
                "message": f"成功将类别 '{class_name}' 遗忘为背景类",
                "model_info": self.model.get_model_info()
            }
        else:
            return {
                "success": False,
                "error": "遗忘操作失败",
                "class_name": class_name
            }
    
    def restore_class(self, class_name: str) -> Dict:
        """
        恢复已遗忘的类别
        
        Args:
            class_name: 要恢复的类别名称
            
        Returns:
            恢复操作结果
        """
        if class_name not in self.model.forgotten_classes:
            return {
                "success": False,
                "error": f"类别 '{class_name}' 未被遗忘，无需恢复",
                "class_name": class_name
            }
        
        success = self.model.restore_class(class_name)
        
        if success:
            return {
                "success": True,
                "class_name": class_name,
                "message": f"成功恢复类别 '{class_name}'",
                "model_info": self.model.get_model_info()
            }
        else:
            return {
                "success": False,
                "error": "恢复操作失败",
                "class_name": class_name
            }
    
    def get_unlearning_history(self) -> List[Dict]:
        """获取遗忘历史记录"""
        return self.unlearning_history.copy()
    
    def get_statistics(self) -> Dict:
        """获取Unlearning统计信息"""
        return {
            "total_unlearning_operations": len(self.unlearning_history),
            "forgotten_classes": list(self.model.forgotten_classes),
            "forgotten_count": len(self.model.forgotten_classes),
            "model_performance": self.model.performance_metrics.copy()
        }


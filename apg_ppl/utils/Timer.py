"""
通用的计时器工具类，支持上下文管理器、手动计时、自动打印和累计统计。
"""

from time import time, sleep
from typing import Optional, Dict
from contextlib import contextmanager
import asyncio
from contextlib import asynccontextmanager


class Timer:
    """
    通用的计时器类，支持多种使用方式：
    1. 上下文管理器（with语句）
    2. 手动start/stop
    3. 自动打印功能
    4. 累计时间统计
    5. 支持同步和异步
    """
    
    def __init__(
        self,
        name: str = "Timer",
        auto_print: bool = True,
        print_format: str = "{name} Done! (耗时: {elapsed:.3f}秒)",
        accumulate: bool = False,
        accumulate_dict: Optional[Dict[str, float]] = None,
    ):
        """
        初始化计时器。
        
        参数:
            name: 计时器名称，用于打印和累计统计
            auto_print: 是否自动打印计时结果
            print_format: 打印格式字符串，支持 {name} 和 {elapsed} 占位符
            accumulate: 是否累计时间（用于多次调用同一操作）
            accumulate_dict: 用于累计时间的字典，如果为None且accumulate=True，则使用内部字典
        """
        self.name = name
        self.auto_print = auto_print
        self.print_format = print_format
        self.accumulate = accumulate
        self._start_time: Optional[float] = None
        self._elapsed: float = 0.0
        
        # 累计时间字典
        if accumulate_dict is not None:
            self.accumulate_dict = accumulate_dict
        elif accumulate:
            self.accumulate_dict: Dict[str, float] = {}
        else:
            self.accumulate_dict = None
    
    def start(self) -> 'Timer':
        """开始计时。"""
        self._start_time = time()
        return self
    
    def stop(self) -> float:
        """
        停止计时并返回耗时（秒）。
        
        返回:
            耗时（秒）
        """
        if self._start_time is None:
            raise ValueError("Timer not started. Call start() first.")
        
        self._elapsed = time() - self._start_time
        self._start_time = None
        
        # 累计时间
        if self.accumulate and self.accumulate_dict is not None:
            if self.name not in self.accumulate_dict:
                self.accumulate_dict[self.name] = 0.0
            self.accumulate_dict[self.name] += self._elapsed
        
        # 自动打印
        if self.auto_print:
            print(self.print_format.format(name=self.name, elapsed=self._elapsed))
        
        return self._elapsed
    
    def get_elapsed(self) -> float:
        """
        获取当前耗时（如果正在计时，返回从开始到现在的耗时；如果已停止，返回总耗时）。
        
        返回:
            耗时（秒）
        """
        if self._start_time is not None:
            return time() - self._start_time
        return self._elapsed
    
    def reset(self) -> 'Timer':
        """重置计时器。"""
        self._start_time = None
        self._elapsed = 0.0
        return self
    
    def __enter__(self) -> 'Timer':
        """上下文管理器入口。"""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口。"""
        self.stop()
        return False
    
    @asynccontextmanager
    async def async_context(self):
        """异步上下文管理器。"""
        self.start()
        try:
            yield self
        finally:
            self.stop()


class TimerManager:
    """
    计时器管理器，用于管理多个计时器的累计统计和总时间统计。
    """
    
    def __init__(self, auto_print_summary: bool = True):
        """
        初始化计时器管理器。
        
        参数:
            auto_print_summary: 是否自动打印统计摘要
        """
        self.module_times: Dict[str, float] = {}
        self.total_start_time: Optional[float] = None
        self.auto_print_summary = auto_print_summary
    
    def start_total(self):
        """开始总计时。"""
        self.total_start_time = time()
    
    def get_timer(
        self,
        name: str,
        auto_print: bool = True,
        print_format: str = "{name} Done! (耗时: {elapsed:.3f}秒)",
    ) -> Timer:
        """
        获取一个累计计时器。
        
        参数:
            name: 计时器名称
            auto_print: 是否自动打印
            print_format: 打印格式
        
        返回:
            Timer实例，已配置为累计模式
        """
        return Timer(
            name=name,
            auto_print=auto_print,
            print_format=print_format,
            accumulate=True,
            accumulate_dict=self.module_times,
        )
    
    def print_summary(self):
        """打印统计摘要。"""
        if self.total_start_time is None:
            print("Warning: Total timer not started.")
            return
        
        total_time = time() - self.total_start_time
        
        print("\n" + "="*60)
        print("总耗时统计:")
        print("="*60)
        for module_name, module_time in self.module_times.items():
            percentage = (module_time / total_time * 100) if total_time > 0 else 0.0
            print(f"  {module_name:15s}: {module_time:8.3f}秒 ({percentage:5.2f}%)")
        print("="*60)
        print(f"  总耗时        : {total_time:8.3f}秒")
        print("="*60 + "\n")
        
        # 强制刷新输出缓冲区
        import sys
        sys.stdout.flush()
    
    def __enter__(self) -> 'TimerManager':
        """上下文管理器入口。"""
        self.start_total()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口。"""
        if self.auto_print_summary:
            self.print_summary()
        return False

# -----------------------------------------------------------------------------------------
# 示例
# -----------------------------------------------------------------------------------------

def demo_basic_timer():
    """示例1: 基本的上下文管理器使用"""
    print("\n" + "="*60)
    print("示例1: 基本的上下文管理器使用")
    print("="*60)
    
    # 使用默认格式
    with Timer("数据处理"):
        # 模拟一些工作
        sleep(0.1)
    
    # 自定义打印格式
    with Timer("文件读取", print_format="读取文件 {name} 完成，耗时 {elapsed:.2f}秒"):
        sleep(0.05)


def demo_manual_timer():
    """示例2: 手动start/stop使用"""
    print("\n" + "="*60)
    print("示例2: 手动start/stop使用")
    print("="*60)
    
    timer = Timer("手动计时", auto_print=False)
    timer.start()
    sleep(0.1)
    elapsed = timer.stop()
    print(f"手动计时结果: {elapsed:.3f}秒")


def demo_custom_format():
    """示例3: 自定义打印格式"""
    print("\n" + "="*60)
    print("示例3: 自定义打印格式")
    print("="*60)
    
    # 使用分钟单位（注意：elapsed 是秒，如果需要分钟需要手动转换）
    with Timer("长时间任务", print_format="任务 {name} 完成，耗时 {elapsed:.3f} 秒"):
        sleep(0.1)


def demo_accumulate():
    """示例4: 累计时间统计"""
    print("\n" + "="*60)
    print("示例4: 累计时间统计")
    print("="*60)
    
    accumulate_dict = {}
    timer = Timer("循环操作", accumulate=True, accumulate_dict=accumulate_dict)
    
    # 多次执行同一操作，时间会累计
    for i in range(3):
        with timer:
            sleep(0.05)
    
    print(f"累计总耗时: {accumulate_dict['循环操作']:.3f}秒")


async def demo_async_timer():
    """示例5: 异步上下文管理器"""
    print("\n" + "="*60)
    print("示例5: 异步上下文管理器")
    print("="*60)
    
    timer = Timer("异步任务", print_format="异步任务 {name} 完成，耗时 {elapsed:.3f}秒")
    
    async with timer.async_context():
        # 模拟异步操作
        await asyncio.sleep(0.1)


def demo_timer_manager():
    """示例6: TimerManager 使用"""
    print("\n" + "="*60)
    print("示例6: TimerManager 使用")
    print("="*60)
    
    timer_manager = TimerManager()
    timer_manager.start_total()
    
    # 获取不同的计时器
    planning_timer = timer_manager.get_timer(
        "planning",
        print_format="规划模块完成，耗时: {elapsed:.3f}秒"
    )
    retrieval_timer = timer_manager.get_timer(
        "retrieval",
        print_format="检索模块完成，耗时: {elapsed:.3f}秒"
    )
    answer_timer = timer_manager.get_timer(
        "answer",
        print_format="回答模块完成，耗时: {elapsed:.3f}秒"
    )
    
    # 模拟多次调用
    with planning_timer:
        sleep(0.05)
    
    with retrieval_timer:
        sleep(0.08)
    
    with answer_timer:
        sleep(0.06)
    
    # 再次调用规划模块（累计）
    with planning_timer:
        sleep(0.04)
    
    # 打印统计摘要
    timer_manager.print_summary()


async def demo_async_timer_manager():
    """示例7: 异步环境下的TimerManager使用"""
    print("\n" + "="*60)
    print("示例7: 异步环境下的TimerManager使用")
    print("="*60)
    
    timer_manager = TimerManager()
    timer_manager.start_total()
    
    planning_timer = timer_manager.get_timer("planning")
    retrieval_timer = timer_manager.get_timer("retrieval")
    
    # 同步操作
    with planning_timer:
        sleep(0.05)
    
    # 异步操作
    async with retrieval_timer.async_context():
        await asyncio.sleep(0.08)
    
    timer_manager.print_summary()


def main():
    """主函数：运行所有示例"""
    print("\n" + "="*60)
    print("Timer 使用示例")
    print("="*60)
    
    # 同步示例
    demo_basic_timer()
    demo_manual_timer()
    demo_custom_format()
    demo_accumulate()
    demo_timer_manager()
    
    # 异步示例
    print("\n运行异步示例...")
    asyncio.run(demo_async_timer())
    asyncio.run(demo_async_timer_manager())
    
    print("\n" + "="*60)
    print("所有示例运行完成！")
    print("="*60)


if __name__ == "__main__":
    main()

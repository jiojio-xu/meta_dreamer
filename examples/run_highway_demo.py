#!/usr/bin/env python3
"""
高速公路场景演示启动器

这个脚本提供了简单的方式来运行各种高速公路场景演示。
"""

import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def show_menu():
    """显示菜单"""
    print("MetaDrive 高速公路场景演示")
    print("=" * 50)
    print("选择要运行的演示:")
    print("1. 快速演示 - 简单快速的高速公路场景展示")
    print("2. 完整演示 - 包含所有功能的详细演示")
    print("3. 可视化演示 - 高级可视化功能演示")
    print("4. 场景展示 - 专业的场景展示")
    print("5. 自定义场景 - 创建自定义高速公路场景")
    print("6. 上匝道汇入场景 - 专门的上匝道汇入训练")
    print("7. 退出")
    print("=" * 50)

def run_quick_demo():
    """运行快速演示"""
    print("启动快速演示...")
    try:
        from quick_highway_demo import main as quick_main
        quick_main()
    except ImportError as e:
        print(f"无法导入快速演示模块: {e}")
        print("请确保 quick_highway_demo.py 文件存在")

def run_full_demo():
    """运行完整演示"""
    print("启动完整演示...")
    try:
        from custom_highway_scenario import main as custom_main
        custom_main()
    except ImportError as e:
        print(f"无法导入完整演示模块: {e}")
        print("请确保 custom_highway_scenario.py 文件存在")

def run_visualization_demo():
    """运行可视化演示"""
    print("启动可视化演示...")
    try:
        from visualize_highway_scenarios import main as viz_main
        viz_main()
    except ImportError as e:
        print(f"无法导入可视化演示模块: {e}")
        print("请确保 visualize_highway_scenarios.py 文件存在")

def run_showcase_demo():
    """运行场景展示"""
    print("启动场景展示...")
    try:
        from showcase_highway_scenarios import main as showcase_main
        showcase_main()
    except ImportError as e:
        print(f"无法导入场景展示模块: {e}")
        print("请确保 showcase_highway_scenarios.py 文件存在")

def run_custom_scenario():
    """运行自定义场景"""
    print("启动自定义场景创建...")
    try:
        from simple_highway_builder import main as builder_main
        builder_main()
    except ImportError as e:
        print(f"无法导入自定义场景模块: {e}")
        print("请确保 simple_highway_builder.py 文件存在")

def run_on_ramp_demo():
    """运行上匝道汇入演示"""
    print("启动上匝道汇入场景演示...")
    try:
        from on_ramp_highway_scenario import main as on_ramp_main
        on_ramp_main()
    except ImportError as e:
        print(f"无法导入上匝道汇入模块: {e}")
        print("请确保 on_ramp_highway_scenario.py 文件存在")

def check_dependencies():
    """检查依赖"""
    try:
        import metadrive
        print("✓ MetaDrive 已安装")
        return True
    except ImportError:
        print("✗ MetaDrive 未安装")
        print("请先安装 MetaDrive: pip install -e .")
        return False

def main():
    """主函数"""
    print("MetaDrive 高速公路场景演示启动器")
    print("=" * 50)
    
    # 检查依赖
    if not check_dependencies():
        return
    
    while True:
        show_menu()
        choice = input("请输入选择 (1-7): ").strip()
        
        if choice == "1":
            run_quick_demo()
        elif choice == "2":
            run_full_demo()
        elif choice == "3":
            run_visualization_demo()
        elif choice == "4":
            run_showcase_demo()
        elif choice == "5":
            run_custom_scenario()
        elif choice == "6":
            run_on_ramp_demo()
        elif choice == "7":
            print("退出演示")
            break
        else:
            print("无效选择，请重新输入")
        
        print("\n" + "="*50)

if __name__ == "__main__":
    main()

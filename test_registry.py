#!/usr/bin/env python3
"""
模型注册表测试脚本
用于验证 model_registry.yaml 配置是否正确
"""

import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(__file__))

from model_registry import get_registry

def test_registry():
    """测试注册表功能"""
    print("=" * 60)
    print("🧪 模型注册表测试")
    print("=" * 60)
    
    # 获取注册表实例
    registry = get_registry()
    
    # 测试1: 获取所有业务类型
    print("\n📋 测试1: 支持的业务类型")
    business_types = registry.get_business_types()
    for bt in business_types:
        print(f"   ✓ {bt}")
    
    # 测试2: 获取图像分析模型
    print("\n📋 测试2: 图像分析模型")
    image_models = registry.get_all_models('image_analysis')
    print(f"   找到 {len(image_models)} 个模型")
    for model in image_models[:3]:  # 只显示前3个
        print(f"   ✓ {model['series']} - {model['model_name']}")
        print(f"     仓库: {model['repo']}")
        print(f"     变体: {len(model['variants'])} 个")
    
    # 测试3: 获取可下载模型
    print("\n📋 测试3: 可下载模型列表")
    downloadable = registry.get_downloadable_models('image_analysis')
    print(f"   找到 {len(downloadable)} 个可下载变体")
    for display_name, info in downloadable[:5]:  # 只显示前5个
        print(f"   ✓ {display_name}")
        print(f"     大小: {info['size']}")
        if info['recommended']:
            print(f"     ⭐ 推荐")
    
    # 测试4: 智能匹配 mmproj
    print("\n📋 测试4: 智能匹配 mmproj")
    test_files = [
        "qwen2.5-vl-3b-instruct-Q4_K_M.gguf",
        "Qwen2.5-VL-7B-NSFW-Caption-V4.Q8_0.gguf",
        "Qwen3-VL-8B-Thinking-Q4_K_M.gguf",
    ]
    for filename in test_files:
        mmproj = registry.smart_match_mmproj(filename)
        print(f"   {filename}")
        print(f"   → {mmproj if mmproj else '❌ 未匹配'}")
    
    # 测试5: 获取下载信息
    print("\n📋 测试5: 获取下载信息")
    test_file = "qwen2.5-vl-3b-instruct-Q4_K_M.gguf"
    info = registry.get_model_download_info(test_file)
    if info:
        print(f"   文件: {info['filename']}")
        print(f"   仓库: {info['repo']}")
        print(f"   mmproj: {info['mmproj']}")
        print(f"   URL: {info['url'][:60]}...")
    else:
        print(f"   ❌ 未找到下载信息")
    
    # 测试6: 获取推荐配置
    print("\n📋 测试6: 推荐配置")
    levels = ['beginner', 'balanced', 'quality']
    for level in levels:
        rec = registry.get_recommendations(level)
        print(f"   {level}: {rec}")
    
    # 测试7: 文本生成模型
    print("\n📋 测试7: 文本生成模型")
    text_models = registry.get_all_models('text_generation')
    print(f"   找到 {len(text_models)} 个模型")
    for model in text_models[:2]:
        print(f"   ✓ {model['series']} - {model['model_name']}")
    
    # 测试8: 视频分析模型
    print("\n📋 测试8: 视频分析模型")
    video_models = registry.get_all_models('video_analysis')
    print(f"   找到 {len(video_models)} 个模型")
    for model in video_models:
        print(f"   ✓ {model['series']} - {model['model_name']}")
        if model.get('capabilities'):
            print(f"     能力: {', '.join(model['capabilities'])}")
    
    print("\n" + "=" * 60)
    print("✅ 所有测试完成！")
    print("=" * 60)

if __name__ == "__main__":
    try:
        test_registry()
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

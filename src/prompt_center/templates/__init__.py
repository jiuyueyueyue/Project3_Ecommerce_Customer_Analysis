"""
templates package
=================
按业务场景分类的 Prompt 模板文件。

每个 .py 文件定义一个场景的 System Prompt 和可选的 Few-Shot 示例。
模板使用 {variable_name} 占位符，运行时由 template_loader 注入变量。
"""

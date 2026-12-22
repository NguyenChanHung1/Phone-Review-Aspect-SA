"""Method implementations, one module per method, or one subpackage for a method
with several files (e.g. llm_prompting/).

Every module and subpackage in this package is imported by
`runner.load_methods`, which registers the BaseMethod subclasses it defines.
A subpackage must import its method class in its `__init__.py`. Names that
start with "_" are skipped.
"""

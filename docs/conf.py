# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'EngiOptiQA'
copyright = '2026, Fabian Key'
author = 'Fabian Key'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = ['sphinx.ext.autodoc', 'sphinx.ext.autosummary']

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# Path to the root of your project, relative to the documentation source directory.
import os
import sys
sys.path.insert(0, os.path.abspath('..'))
autodoc_mock_imports = ['amplify', 'dimod', 'dwave', 'matplotlib', 'mqss', 'numpy', 'openjij', 'pandas', 'pennylane',
                        'prettytable', 'qiskit', 'qiskit_aer', 'qiskit_aqt_provider', 'scipy', 'sympy', 'matplot2tikz']


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'alabaster'
#html_static_path = ['_static']

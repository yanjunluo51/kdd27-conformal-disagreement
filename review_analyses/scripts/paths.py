import os
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT = os.environ.get('KDD1373_ARTIFACT', os.path.join(os.path.dirname(PKG), 'artifact'))  # main reproducibility package
RESULTS = os.environ.get('KDD1373_RESULTS', os.path.join(PKG, 'results'))
DATA = os.path.join(PKG, 'data')
SCRIPTS = os.path.dirname(os.path.abspath(__file__))

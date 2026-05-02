#!/bin/bash
echo "Checking Environment for scientific_paper1..."

python --version
python -c "import numpy; print('numpy:', numpy.__version__)"
python -c "import pandas; print('pandas:', pandas.__version__)"
python -c "import torch; print('torch:', torch.__version__)"
python -c "import torch_geometric; print('torch_geometric:', torch_geometric.__version__)"

echo "Environment Check Completed."

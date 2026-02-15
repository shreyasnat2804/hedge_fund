import nbformat
import sys

def update_notebook(notebook_path):
    print(f"Updating {notebook_path}...")
    try:
        with open(notebook_path, 'r', encoding='utf-8') as f:
            nb = nbformat.read(f, as_version=4)
        
        updated = False
        for cell in nb.cells:
            if cell.cell_type == 'code' and 'CONFIG = {' in cell.source:
                # Check if VOLATILITY_MATCH is already present
                if '"VOLATILITY_MATCH":' not in cell.source:
                    # Insert VOLATILITY_MATCH before the closing brace
                    lines = cell.source.split('\n')
                    new_lines = []
                    found_brace = False
                    for line in lines:
                        if line.strip() == '}' and not found_brace:
                            new_lines.append('    "VOLATILITY_MATCH": True,  # Scale ensemble predictions to match target volatility')
                            new_lines.append(line)
                            found_brace = True
                        else:
                            new_lines.append(line)
                    cell.source = '\n'.join(new_lines)
                    updated = True
                    print(f"  - Added VOLATILITY_MATCH to CONFIG")
            
            # Update args construction
            if cell.cell_type == 'code' and 'regime_adjust=CONFIG.get("REGIME_ADJUST", True),' in cell.source:
                 if 'volatility_match=' not in cell.source:
                    cell.source = cell.source.replace(
                        'regime_adjust=CONFIG.get("REGIME_ADJUST", True),',
                        'regime_adjust=CONFIG.get("REGIME_ADJUST", True),\n    volatility_match=CONFIG.get("VOLATILITY_MATCH", False),'
                    )
                    updated = True
                    print("  - Added volatility_match to Namespace args")

        if updated:
            with open(notebook_path, 'w', encoding='utf-8') as f:
                nbformat.write(nb, f)
            print("  - Saved changes.")
        else:
            print("  - No changes needed.")

    except Exception as e:
        print(f"  - Failed: {e}")

if __name__ == "__main__":
    update_notebook("driver.ipynb")
    update_notebook("local.ipynb")

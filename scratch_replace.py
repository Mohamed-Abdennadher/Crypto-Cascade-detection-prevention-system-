import re

with open(r'c:\Users\Mohamed\Desktop\swarm_fin_agent\app\src\agents\oracle.py', 'r') as f:
    content = f.read()

content = re.sub(r'state\[\"([a-zA-Z_]+)\"\]', r'state.\1', content)
content = re.sub(r'state\.get\(\"([a-zA-Z_]+)\",\s*([^)]+)\)', r'getattr(state, "\1", \2)', content)

content = re.sub(r'pred\[\"([a-zA-Z_]+)\"\]', r'pred.\1', content)

content = content.replace('from typing import Optional, TypedDict', 'from typing import Optional\nfrom pydantic import BaseModel, Field')

content = content.replace('class Prediction(TypedDict):', 'class Prediction(BaseModel):')
content = content.replace('class OracleState(TypedDict):', 'class OracleState(BaseModel):')

with open(r'c:\Users\Mohamed\Desktop\swarm_fin_agent\app\src\agents\oracle.py', 'w') as f:
    f.write(content)
print('Done!')

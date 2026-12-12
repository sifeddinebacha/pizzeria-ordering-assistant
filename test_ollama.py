import os
os.environ['OLLAMA_MODEL'] = 'qwen2.5:7b'

from src.agent import PizzeriaAssistant
a = PizzeriaAssistant(mode='full_prompt')

# Test 1: menu/price question
reply, ticket = a.chat("Salam, chhal dir pizza Margherita kbra chez Pizza Fesdis ? W est-ce que 3andkom sushi ?")
print("TEST 1 - Price question:")
print("REPLY:", reply[:200], "...")
print()

# Test 2: ordering
reply, ticket = a.chat("Bghit order une pizza Margherita large chez Pizza Fesdis, svp.")
print("TEST 2 - Order:")
print("REPLY:", reply[:300], "...")
print("TICKET:", ticket.restaurant_name, ticket.total_da, "DA")
print("ITEMS:", [(i.item_name, i.size, i.quantity) for i in ticket.items])
print()

# Test 3: French
reply, ticket = a.chat("Bonjour, je veux commander une pizza Reine moyenne chez Pizza Batna Centre.")
print("TEST 3 - French order:")
print("REPLY:", reply[:300], "...")
print("TICKET:", ticket.restaurant_name, ticket.total_da, "DA")

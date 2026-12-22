import tiktoken

enc = tiktoken.encoding_for_model("gpt-4o")

text = "Hello, I am Devarsh patel"
tokens = enc.encode(text)

print("Tokens:", tokens)

tokens=[13225, 11, 357, 939, 1516, 1465, 1116, 2506, 296]
tokens=enc.decode(tokens)
print("Tokens:", tokens)
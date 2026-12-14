from src.chains import chain

for chunk in chain.stream({
    "topic": "RDS",
    "level": "beginner"
}):
    print(chunk,end="",flush=True)

print()

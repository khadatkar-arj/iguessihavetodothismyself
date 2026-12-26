import sys


def prob1():
    file = str(input("Enter values"))
    A,C,G,T = 0,0,0,0
    for i in file:
        if i == "A":
            A += 1
        elif i == "C":
            C +=1
        elif i == "G":
            G += 1
        elif i == "T":
            T += 1
    print(A, C, G, T)
def prob2():
    file = str(input("Enter values"))
    store = []
    for i in file:
        if i == "T":
            store.append("U")
        else:
            store.append(i)
    for i in store:
        print(i, end="")
    print(" ")
def prob3():
    seq = input("Enter values: ").strip().upper()
    dictc = {"A": "T", "T": "A", "C": "G", "G": "C"}

    r = list(seq)
    r.reverse()  # Reverses in place; do NOT assign r = r.reverse()

    complement = [dictc[base] for base in r]
    print("".join(complement))

def prob4():
    print("Paste FASTA input, then press Enter on a blank line:")
    lines_all = []
    while True:
        line = input()
        if line.strip() == "":
            break
        lines_all.append(line)

    raw = "\n".join(lines_all).strip()
    entries = raw.split(">")

    gc_by_id = {}

    for entry in entries:
        entry = entry.strip()
        if not entry:
            continue

        lines = entry.splitlines()
        seq_id = lines[0].strip()
        dna = "".join(line.strip().upper() for line in lines[1:])

        if not dna:
            continue

        gc_count = dna.count("G") + dna.count("C")
        gc_percent = (gc_count / len(dna)) * 100
        gc_by_id[seq_id] = gc_percent

    if not gc_by_id:
        print("No valid FASTA sequences were read.")
        return

    best_id = max(gc_by_id, key=gc_by_id.get)
    print(best_id)
    print(f"{gc_by_id[best_id]:.6f}")
functions = [prob1, prob2,prob3, prob4]
functions[int(input("Enter problem number: ")) - 1]()
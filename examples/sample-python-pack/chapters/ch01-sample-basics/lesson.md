# Sample Python Basics

Python's data model lets custom classes integrate with built-in functions such as `len()` and indexing (`[]`) by implementing special methods like `__len__` and `__getitem__`.

```python runnable id="sample-01"
class Box:
    def __init__(self, items):
        self._items = list(items)

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        return self._items[index]


box = Box(["alpha", "beta", "gamma"])
print(len(box), box[1], list(box))
```

Tuples hold references to objects. Even when a tuple itself is immutable, a mutable object nested inside it can still be mutated in place before tuple item reassignment raises a `TypeError`:

```python runnable id="sample-02" expect_error="TypeError"
t = (1, 2, [30, 40])
t[2] += [50, 60]
```

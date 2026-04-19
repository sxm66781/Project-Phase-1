"""
Dynamic Inventory Management System
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, List, Tuple
import csv
import time
import random
import os


# ============================================================
# DATA MODEL
# ============================================================

@dataclass
class Product:
    """Represents a single product in the inventory."""
    product_id: str
    name: str
    category: str
    quantity: int
    price: float

    def __str__(self) -> str:
        return (
            f"Product(id={self.product_id}, name={self.name}, "
            f"category={self.category}, quantity={self.quantity}, price={self.price:.2f})"
        )


# ============================================================
# CUSTOM HASH TABLE
# ============================================================

class HashTable:
    """
    A simple custom hash table using separate chaining.
    Stores key-value pairs:
    - key: product_id
    - value: Product object
    """

    def __init__(self, capacity: int = 211) -> None:
        self.capacity = capacity
        self.size = 0
        self.buckets: List[List[Tuple[str, Any]]] = [[] for _ in range(capacity)]

    def _hash(self, key: str) -> int:
        """Generate a hash index for a given key."""
        return sum(ord(ch) for ch in key) % self.capacity

    def put(self, key: str, value: Any) -> None:
        """Insert or update a key-value pair."""
        index = self._hash(key)
        bucket = self.buckets[index]

        for i, (existing_key, _) in enumerate(bucket):
            if existing_key == key:
                bucket[i] = (key, value)
                return

        bucket.append((key, value))
        self.size += 1

    def get(self, key: str) -> Optional[Any]:
        """Retrieve a value by key."""
        index = self._hash(key)
        bucket = self.buckets[index]

        for existing_key, value in bucket:
            if existing_key == key:
                return value
        return None

    def remove(self, key: str) -> bool:
        """Remove a key-value pair by key."""
        index = self._hash(key)
        bucket = self.buckets[index]

        for i, (existing_key, _) in enumerate(bucket):
            if existing_key == key:
                del bucket[i]
                self.size -= 1
                return True
        return False

    def values(self) -> List[Any]:
        """Return all stored values."""
        result: List[Any] = []
        for bucket in self.buckets:
            for _, value in bucket:
                result.append(value)
        return result

    def keys(self) -> List[str]:
        """Return all stored keys."""
        result: List[str] = []
        for bucket in self.buckets:
            for key, _ in bucket:
                result.append(key)
        return result

    def __len__(self) -> int:
        return self.size


# ============================================================
# CUSTOM BINARY SEARCH TREE
# ============================================================

class BSTNode:
    """Node for BST indexed by (price, product_id)."""

    def __init__(self, key: Tuple[float, str], product: Product) -> None:
        self.key = key
        self.product = product
        self.left: Optional["BSTNode"] = None
        self.right: Optional["BSTNode"] = None


class BinarySearchTree:
    """
    BST for maintaining products in sorted order by price.
    Key format:
    (price, product_id)
    """

    def __init__(self) -> None:
        self.root: Optional[BSTNode] = None

    def insert(self, key: Tuple[float, str], product: Product) -> None:
        """Insert a node into the BST."""
        self.root = self._insert_recursive(self.root, key, product)

    def _insert_recursive(
        self,
        node: Optional[BSTNode],
        key: Tuple[float, str],
        product: Product
    ) -> BSTNode:
        if node is None:
            return BSTNode(key, product)

        if key < node.key:
            node.left = self._insert_recursive(node.left, key, product)
        elif key > node.key:
            node.right = self._insert_recursive(node.right, key, product)
        else:
            node.product = product

        return node

    def delete(self, key: Tuple[float, str]) -> None:
        """Delete a node from the BST."""
        self.root = self._delete_recursive(self.root, key)

    def _delete_recursive(
        self,
        node: Optional[BSTNode],
        key: Tuple[float, str]
    ) -> Optional[BSTNode]:
        if node is None:
            return None

        if key < node.key:
            node.left = self._delete_recursive(node.left, key)
        elif key > node.key:
            node.right = self._delete_recursive(node.right, key)
        else:
            if node.left is None:
                return node.right
            if node.right is None:
                return node.left

            successor = self._min_value_node(node.right)
            node.key = successor.key
            node.product = successor.product
            node.right = self._delete_recursive(node.right, successor.key)

        return node

    def _min_value_node(self, node: BSTNode) -> BSTNode:
        """Return the node with minimum key in a subtree."""
        current = node
        while current.left is not None:
            current = current.left
        return current

    def inorder(self) -> List[Product]:
        """Return products sorted by price ascending."""
        result: List[Product] = []
        self._inorder_recursive(self.root, result)
        return result

    def _inorder_recursive(self, node: Optional[BSTNode], result: List[Product]) -> None:
        if node is not None:
            self._inorder_recursive(node.left, result)
            result.append(node.product)
            self._inorder_recursive(node.right, result)

    def reverse_inorder(self) -> List[Product]:
        """Return products sorted by price descending."""
        result: List[Product] = []
        self._reverse_inorder_recursive(self.root, result)
        return result

    def _reverse_inorder_recursive(self, node: Optional[BSTNode], result: List[Product]) -> None:
        if node is not None:
            self._reverse_inorder_recursive(node.right, result)
            result.append(node.product)
            self._reverse_inorder_recursive(node.left, result)


# ============================================================
# INVENTORY MANAGER
# ============================================================

class InventoryManager:
    """
    Inventory application that combines:
    - HashTable for fast lookup
    - BST for sorted price access
    """

    def __init__(self) -> None:
        self.products = HashTable()
        self.price_index = BinarySearchTree()

    def add_product(self, product: Product) -> None:
        """Add a new product or replace an existing one."""
        existing = self.products.get(product.product_id)
        if existing is not None:
            self.price_index.delete((existing.price, existing.product_id))

        self.products.put(product.product_id, product)
        self.price_index.insert((product.price, product.product_id), product)

    def get_product(self, product_id: str) -> Optional[Product]:
        """Find a product by ID."""
        return self.products.get(product_id)

    def remove_product(self, product_id: str) -> bool:
        """Delete a product by ID."""
        existing = self.products.get(product_id)
        if existing is None:
            return False

        self.price_index.delete((existing.price, existing.product_id))
        return self.products.remove(product_id)

    def update_quantity(self, product_id: str, new_quantity: int) -> bool:
        """Update the quantity of a product."""
        if new_quantity < 0:
            raise ValueError("Quantity cannot be negative.")

        product = self.products.get(product_id)
        if product is None:
            return False

        product.quantity = new_quantity
        self.products.put(product_id, product)
        return True

    def update_price(self, product_id: str, new_price: float) -> bool:
        """Update the price of a product."""
        if new_price < 0:
            raise ValueError("Price cannot be negative.")

        product = self.products.get(product_id)
        if product is None:
            return False

        self.price_index.delete((product.price, product.product_id))
        product.price = new_price
        self.products.put(product_id, product)
        self.price_index.insert((product.price, product.product_id), product)
        return True

    def get_products_by_category(self, category: str) -> List[Product]:
        """Return all products in a given category."""
        return [
            product for product in self.products.values()
            if product.category.lower() == category.lower()
        ]

    def get_low_stock_products(self, threshold: int = 5) -> List[Product]:
        """Return all products with quantity less than or equal to threshold."""
        return [
            product for product in self.products.values()
            if product.quantity <= threshold
        ]

    def get_all_products_sorted_by_price(self, descending: bool = False) -> List[Product]:
        """Return all products sorted by price."""
        return self.price_index.reverse_inorder() if descending else self.price_index.inorder()

    def total_inventory_value(self) -> float:
        """Compute total inventory value."""
        return sum(product.quantity * product.price for product in self.products.values())

    def display_inventory(self, limit: Optional[int] = None) -> None:
        """Display products in the inventory."""
        values = self.products.values()
        if limit is not None:
            values = values[:limit]

        for product in values:
            print(product)

    def count_products(self) -> int:
        """Return total number of products."""
        return len(self.products)


# ============================================================
# CSV LOADING
# ============================================================

def load_data_from_csv(file_path: str, manager: InventoryManager) -> int:
    """
    Load products from CSV and insert them into the inventory manager.
    Returns the number of records loaded.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    loaded_count = 0

    with open(file_path, mode="r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            product = Product(
                product_id=row["product_id"].strip(),
                name=row["name"].strip(),
                category=row["category"].strip(),
                quantity=int(row["quantity"]),
                price=float(row["price"])
            )
            manager.add_product(product)
            loaded_count += 1

    return loaded_count


# ============================================================
# TESTS
# ============================================================

def run_tests() -> None:
    """Run basic correctness tests."""
    print("\nRunning tests...")
    manager = InventoryManager()

    p1 = Product("P001", "Laptop", "Electronics", 10, 850.00)
    p2 = Product("P002", "Mouse", "Electronics", 4, 25.50)
    p3 = Product("P003", "Chair", "Furniture", 7, 120.00)

    manager.add_product(p1)
    manager.add_product(p2)
    manager.add_product(p3)

    assert manager.count_products() == 3
    assert manager.get_product("P001") is not None
    assert manager.get_product("PX99") is None

    assert manager.update_quantity("P002", 8) is True
    assert manager.get_product("P002").quantity == 8

    assert manager.update_price("P003", 150.00) is True
    assert manager.get_product("P003").price == 150.00

    sorted_products = manager.get_all_products_sorted_by_price()
    assert sorted_products[0].price <= sorted_products[-1].price

    electronics = manager.get_products_by_category("Electronics")
    assert len(electronics) == 2

    assert manager.remove_product("P001") is True
    assert manager.get_product("P001") is None
    assert manager.count_products() == 2

    try:
        manager.update_quantity("P002", -1)
        raise AssertionError("Negative quantity should raise ValueError.")
    except ValueError:
        pass

    try:
        manager.update_price("P002", -9.99)
        raise AssertionError("Negative price should raise ValueError.")
    except ValueError:
        pass

    print("All tests passed.")


# ============================================================
# BENCHMARKING
# ============================================================

def benchmark_inventory(manager: InventoryManager, n_lookups: int = 1000) -> None:
    """
    Run basic search benchmark using loaded dataset.
    """
    total_products = manager.count_products()
    if total_products == 0:
        print("\nBenchmark skipped: no products loaded.")
        return

    print(f"\nRunning benchmark on {total_products} loaded products...")

    product_ids = manager.products.keys()
    if not product_ids:
        print("No product IDs available for benchmark.")
        return

    start_time = time.perf_counter()

    for _ in range(n_lookups):
        key = random.choice(product_ids)
        manager.get_product(key)

    end_time = time.perf_counter()

    print(f"Completed {n_lookups} lookups in {end_time - start_time:.6f} seconds.")


# ============================================================
# DEMO
# ============================================================

def demo() -> None:
    """Demonstrate dataset loading and key operations."""
    print("Dynamic Inventory Management System")
    print("-" * 50)

    manager = InventoryManager()

    dataset_file = "inventory_dataset.csv"

    try:
        loaded = load_data_from_csv(dataset_file, manager)
        print(f"\nLoaded {loaded} products from '{dataset_file}'.")
    except FileNotFoundError as error:
        print(f"\nError: {error}")
        print("Make sure 'inventory_dataset.csv' is in the same folder as main.py.")
        return
    except Exception as error:
        print(f"\nUnexpected error while loading dataset: {error}")
        return

    print(f"Total products in inventory: {manager.count_products()}")

    print("\nFirst 10 products:")
    manager.display_inventory(limit=10)

    print("\nSearching for product P0001:")
    product = manager.get_product("P0001")
    if product:
        print(product)
    else:
        print("Product P0001 not found.")

    print("\nLow stock products (threshold = 5):")
    low_stock = manager.get_low_stock_products(5)
    for product in low_stock[:10]:
        print(product)
    print(f"Total low stock products: {len(low_stock)}")

    print("\nProducts sorted by price (lowest 10):")
    sorted_products = manager.get_all_products_sorted_by_price()
    for product in sorted_products[:10]:
        print(product)

    print("\nUpdating a sample product...")
    if manager.get_product("P0001") is not None:
        manager.update_quantity("P0001", 99)
        manager.update_price("P0001", 777.77)
        print(manager.get_product("P0001"))

    print("\nRemoving a sample product P0002...")
    removed = manager.remove_product("P0002")
    print(f"Removed: {removed}")

    print("\nTotal inventory value:")
    print(f"${manager.total_inventory_value():,.2f}")

    benchmark_inventory(manager)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    demo()
    run_tests()
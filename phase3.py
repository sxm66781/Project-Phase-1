from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, List, Tuple, Dict
import time
import random
import os
import sys
import pandas as pd


# ============================================================
# PATH HELPERS
# ============================================================

def get_script_directory() -> str:
    """Return the directory where this script is stored."""
    return os.path.dirname(os.path.abspath(__file__))


def resolve_data_file(filename: str) -> str:
    """
    Resolve a dataset path relative to the script location.
    This prevents 'file not found' errors when PowerShell is opened in a different folder.
    """
    script_dir = get_script_directory()
    full_path = os.path.join(script_dir, filename)
    return full_path


# ============================================================
# DATA MODEL
# ============================================================

@dataclass
class Product:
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
# BASELINE HASH TABLE
# ============================================================

class BaselineHashTable:
    def __init__(self, capacity: int = 211) -> None:
        self.capacity = capacity
        self.size = 0
        self.buckets: List[List[Tuple[str, Any]]] = [[] for _ in range(capacity)]

    def _hash(self, key: str) -> int:
        return sum(ord(ch) for ch in key) % self.capacity

    def put(self, key: str, value: Any) -> None:
        index = self._hash(key)
        bucket = self.buckets[index]

        for i, (existing_key, _) in enumerate(bucket):
            if existing_key == key:
                bucket[i] = (key, value)
                return

        bucket.append((key, value))
        self.size += 1

    def get(self, key: str) -> Optional[Any]:
        index = self._hash(key)
        bucket = self.buckets[index]

        for existing_key, value in bucket:
            if existing_key == key:
                return value
        return None

    def remove(self, key: str) -> bool:
        index = self._hash(key)
        bucket = self.buckets[index]

        for i, (existing_key, _) in enumerate(bucket):
            if existing_key == key:
                del bucket[i]
                self.size -= 1
                return True
        return False

    def values(self) -> List[Any]:
        result: List[Any] = []
        for bucket in self.buckets:
            for _, value in bucket:
                result.append(value)
        return result

    def keys(self) -> List[str]:
        result: List[str] = []
        for bucket in self.buckets:
            for key, _ in bucket:
                result.append(key)
        return result

    def __len__(self) -> int:
        return self.size


# ============================================================
# OPTIMIZED HASH TABLE
# ============================================================

class OptimizedHashTable:
    def __init__(self, capacity: int = 257) -> None:
        self.capacity = capacity
        self.size = 0
        self.buckets: List[List[Tuple[str, Any]]] = [[] for _ in range(capacity)]
        self.load_factor_threshold = 0.75

    def _hash(self, key: str) -> int:
        hash_value = 0
        prime = 31
        for ch in key:
            hash_value = (hash_value * prime + ord(ch)) % self.capacity
        return hash_value

    def _resize(self) -> None:
        old_items: List[Tuple[str, Any]] = []
        for bucket in self.buckets:
            old_items.extend(bucket)

        self.capacity = self.capacity * 2 + 1
        self.buckets = [[] for _ in range(self.capacity)]
        self.size = 0

        for key, value in old_items:
            self.put(key, value)

    def put(self, key: str, value: Any) -> None:
        if (self.size / self.capacity) >= self.load_factor_threshold:
            self._resize()

        index = self._hash(key)
        bucket = self.buckets[index]

        for i, (existing_key, _) in enumerate(bucket):
            if existing_key == key:
                bucket[i] = (key, value)
                return

        bucket.append((key, value))
        self.size += 1

    def get(self, key: str) -> Optional[Any]:
        index = self._hash(key)
        bucket = self.buckets[index]

        for existing_key, value in bucket:
            if existing_key == key:
                return value
        return None

    def remove(self, key: str) -> bool:
        index = self._hash(key)
        bucket = self.buckets[index]

        for i, (existing_key, _) in enumerate(bucket):
            if existing_key == key:
                del bucket[i]
                self.size -= 1
                return True
        return False

    def values(self) -> List[Any]:
        result: List[Any] = []
        for bucket in self.buckets:
            for _, value in bucket:
                result.append(value)
        return result

    def keys(self) -> List[str]:
        result: List[str] = []
        for bucket in self.buckets:
            for key, _ in bucket:
                result.append(key)
        return result

    def collision_count(self) -> int:
        collisions = 0
        for bucket in self.buckets:
            if len(bucket) > 1:
                collisions += len(bucket) - 1
        return collisions

    def __len__(self) -> int:
        return self.size


# ============================================================
# BINARY SEARCH TREE
# ============================================================

class BSTNode:
    def __init__(self, key: Tuple[float, str], product: Product) -> None:
        self.key = key
        self.product = product
        self.left: Optional["BSTNode"] = None
        self.right: Optional["BSTNode"] = None


class BinarySearchTree:
    def __init__(self) -> None:
        self.root: Optional[BSTNode] = None

    def insert(self, key: Tuple[float, str], product: Product) -> None:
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
        current = node
        while current.left is not None:
            current = current.left
        return current

    def inorder(self) -> List[Product]:
        result: List[Product] = []
        self._inorder_recursive(self.root, result)
        return result

    def _inorder_recursive(self, node: Optional[BSTNode], result: List[Product]) -> None:
        if node is not None:
            self._inorder_recursive(node.left, result)
            result.append(node.product)
            self._inorder_recursive(node.right, result)

    def reverse_inorder(self) -> List[Product]:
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
    def __init__(self, optimized: bool = True) -> None:
        self.products = OptimizedHashTable() if optimized else BaselineHashTable()
        self.price_index = BinarySearchTree()

    def add_product(self, product: Product) -> None:
        self._validate_product(product)

        existing = self.products.get(product.product_id)
        if existing is not None:
            self.price_index.delete((existing.price, existing.product_id))

        self.products.put(product.product_id, product)
        self.price_index.insert((product.price, product.product_id), product)

    def get_product(self, product_id: str) -> Optional[Product]:
        if not product_id:
            return None
        return self.products.get(product_id)

    def remove_product(self, product_id: str) -> bool:
        if not product_id:
            return False

        existing = self.products.get(product_id)
        if existing is None:
            return False

        self.price_index.delete((existing.price, existing.product_id))
        return self.products.remove(product_id)

    def update_quantity(self, product_id: str, new_quantity: int) -> bool:
        if new_quantity < 0:
            raise ValueError("Quantity cannot be negative.")

        product = self.products.get(product_id)
        if product is None:
            return False

        product.quantity = new_quantity
        self.products.put(product_id, product)
        return True

    def update_price(self, product_id: str, new_price: float) -> bool:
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
        return [
            product for product in self.products.values()
            if product.category.lower() == category.lower()
        ]

    def get_low_stock_products(self, threshold: int = 5) -> List[Product]:
        return [
            product for product in self.products.values()
            if product.quantity <= threshold
        ]

    def get_all_products_sorted_by_price(self, descending: bool = False) -> List[Product]:
        return self.price_index.reverse_inorder() if descending else self.price_index.inorder()

    def total_inventory_value(self) -> float:
        return sum(product.quantity * product.price for product in self.products.values())

    def count_products(self) -> int:
        return len(self.products)

    def display_inventory(self, limit: Optional[int] = None) -> None:
        values = self.products.values()
        if limit is not None:
            values = values[:limit]
        for product in values:
            print(product)

    @staticmethod
    def _validate_product(product: Product) -> None:
        if not product.product_id.strip():
            raise ValueError("Product ID cannot be empty.")
        if not product.name.strip():
            raise ValueError("Product name cannot be empty.")
        if not product.category.strip():
            raise ValueError("Product category cannot be empty.")
        if product.quantity < 0:
            raise ValueError("Quantity cannot be negative.")
        if product.price < 0:
            raise ValueError("Price cannot be negative.")


# ============================================================
# DATA PREPROCESSING FOR ONLINE RETAIL II
# ============================================================

def infer_category(description: str) -> str:
    text = description.lower()

    if any(word in text for word in ["bag", "storage", "box", "holder", "basket"]):
        return "Storage"
    if any(word in text for word in ["lamp", "light", "lantern", "candle"]):
        return "Lighting"
    if any(word in text for word in ["mug", "plate", "bowl", "cup", "kitchen"]):
        return "Kitchen"
    if any(word in text for word in ["card", "paper", "notebook", "pen", "pencil"]):
        return "Office"
    if any(word in text for word in ["clock", "frame", "mirror", "decoration", "ornament"]):
        return "Home Decor"
    if any(word in text for word in ["toy", "game", "doll", "child"]):
        return "Toys"
    return "General"


def load_online_retail_dataset(
    file_path: str,
    manager: InventoryManager,
    limit: Optional[int] = None
) -> int:
    """
    Load and transform online_retail_II.csv into the format required by the system.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    df = pd.read_csv(file_path)

    required_columns = ["StockCode", "Description", "Quantity", "Price"]
    df = df.dropna(subset=required_columns)
    df = df[df["Quantity"] > 0]
    df = df[df["Price"] > 0]

    if limit is not None:
        df = df.head(limit)

    aggregated: Dict[str, Dict[str, Any]] = {}

    for _, row in df.iterrows():
        product_id = str(row["StockCode"]).strip()
        name = str(row["Description"]).strip()
        quantity = int(row["Quantity"])
        price = float(row["Price"])
        category = infer_category(name)

        if not product_id or not name:
            continue

        if product_id not in aggregated:
            aggregated[product_id] = {
                "name": name,
                "category": category,
                "quantity": quantity,
                "price": price
            }
        else:
            aggregated[product_id]["quantity"] += quantity
            aggregated[product_id]["price"] = price
            aggregated[product_id]["name"] = name
            aggregated[product_id]["category"] = category

    loaded_count = 0

    for product_id, item in aggregated.items():
        try:
            product = Product(
                product_id=product_id,
                name=item["name"],
                category=item["category"],
                quantity=item["quantity"],
                price=item["price"]
            )
            manager.add_product(product)
            loaded_count += 1
        except ValueError:
            continue

    return loaded_count


# ============================================================
# TESTS
# ============================================================

def run_advanced_tests() -> None:
    print("\nRunning advanced tests...")

    manager = InventoryManager(optimized=True)

    p1 = Product("P001", "Laptop", "Electronics", 10, 850.00)
    p2 = Product("P002", "Mouse", "Electronics", 4, 25.50)
    p3 = Product("P003", "Chair", "Furniture", 7, 120.00)

    manager.add_product(p1)
    manager.add_product(p2)
    manager.add_product(p3)

    assert manager.count_products() == 3
    assert manager.get_product("P001") is not None
    assert manager.get_product("NOT_FOUND") is None

    assert manager.update_quantity("P002", 8) is True
    assert manager.get_product("P002").quantity == 8

    assert manager.update_price("P003", 150.00) is True
    assert manager.get_product("P003").price == 150.00

    assert manager.remove_product("P001") is True
    assert manager.get_product("P001") is None

    try:
        manager.add_product(Product("", "Bad", "Test", 1, 10.0))
        raise AssertionError("Empty product ID should fail.")
    except ValueError:
        pass

    try:
        manager.update_quantity("P002", -5)
        raise AssertionError("Negative quantity should fail.")
    except ValueError:
        pass

    try:
        manager.update_price("P002", -10.0)
        raise AssertionError("Negative price should fail.")
    except ValueError:
        pass

    print("All advanced tests passed.")


# ============================================================
# PERFORMANCE BENCHMARKS
# ============================================================

def benchmark_manager(manager: InventoryManager, lookups: int = 2000) -> Tuple[float, float]:
    product_ids = manager.products.keys()
    if not product_ids:
        return 0.0, 0.0

    start_lookup = time.perf_counter()
    for _ in range(lookups):
        key = random.choice(product_ids)
        manager.get_product(key)
    end_lookup = time.perf_counter()

    start_value = time.perf_counter()
    manager.total_inventory_value()
    end_value = time.perf_counter()

    return end_lookup - start_lookup, end_value - start_value


def compare_baseline_vs_optimized(file_path: str, raw_limit: int) -> None:
    baseline_manager = InventoryManager(optimized=False)
    optimized_manager = InventoryManager(optimized=True)

    baseline_loaded = load_online_retail_dataset(file_path, baseline_manager, limit=raw_limit)
    optimized_loaded = load_online_retail_dataset(file_path, optimized_manager, limit=raw_limit)

    baseline_lookup, baseline_value = benchmark_manager(baseline_manager)
    optimized_lookup, optimized_value = benchmark_manager(optimized_manager)

    print(f"\nComparison using first {raw_limit} raw rows")
    print("-" * 60)
    print(f"Baseline loaded products:   {baseline_loaded}")
    print(f"Optimized loaded products:  {optimized_loaded}")
    print(f"Baseline lookup time:       {baseline_lookup:.6f} seconds")
    print(f"Optimized lookup time:      {optimized_lookup:.6f} seconds")
    print(f"Baseline inventory time:    {baseline_value:.6f} seconds")
    print(f"Optimized inventory time:   {optimized_value:.6f} seconds")

    if isinstance(optimized_manager.products, OptimizedHashTable):
        print(f"Optimized hash capacity:    {optimized_manager.products.capacity}")
        print(f"Optimized collisions:       {optimized_manager.products.collision_count()}")


def scaling_test(file_path: str, raw_sizes: List[int]) -> None:
    print("\nScaling Test Results")
    print("=" * 60)

    for raw_size in raw_sizes:
        manager = InventoryManager(optimized=True)
        loaded = load_online_retail_dataset(file_path, manager, limit=raw_size)
        lookup_time, value_time = benchmark_manager(manager)

        print(f"Raw rows processed: {raw_size}")
        print(f"Unique products loaded: {loaded}")
        print(f"  Lookup time: {lookup_time:.6f} seconds")
        print(f"  Inventory value time: {value_time:.6f} seconds")

        if isinstance(manager.products, OptimizedHashTable):
            print(f"  Hash capacity: {manager.products.capacity}")
            print(f"  Collision count: {manager.products.collision_count()}")
        print("-" * 60)


def stress_test(file_path: str, raw_limit: int = 50000) -> None:
    print("\nStress Test")
    print("=" * 60)

    manager = InventoryManager(optimized=True)
    loaded = load_online_retail_dataset(file_path, manager, limit=raw_limit)
    lookup_time, value_time = benchmark_manager(manager, lookups=5000)

    print(f"Raw rows processed: {raw_limit}")
    print(f"Unique products loaded: {loaded}")
    print(f"Stress lookup time (5000 lookups): {lookup_time:.6f} seconds")
    print(f"Total inventory value time: {value_time:.6f} seconds")
    print(f"Stored products: {manager.count_products()}")
    print(f"Approx. values list size: {sys.getsizeof(manager.products.values())} bytes")

    if isinstance(manager.products, OptimizedHashTable):
        print(f"Hash capacity after resizing: {manager.products.capacity}")
        print(f"Collision count: {manager.products.collision_count()}")


# ============================================================
# DEMO
# ============================================================

def demo(file_path: str) -> None:
    print("Phase 3: Optimized Inventory System")
    print("=" * 60)
    print(f"Using dataset: {file_path}")

    manager = InventoryManager(optimized=True)

    try:
        loaded = load_online_retail_dataset(file_path, manager, limit=10000)
        print(f"\nLoaded {loaded} unique products from dataset.")
    except FileNotFoundError as error:
        print(error)
        print("\nMake sure 'online_retail_II.csv' is in the same folder as this script.")
        return

    print(f"Total products in inventory: {manager.count_products()}")

    print("\nFirst 5 products:")
    manager.display_inventory(limit=5)

    sample_keys = manager.products.keys()
    if sample_keys:
        sample_id = sample_keys[0]
        print(f"\nSearching for product {sample_id}:")
        print(manager.get_product(sample_id))

        print(f"\nUpdating {sample_id}...")
        current_product = manager.get_product(sample_id)
        if current_product is not None:
            manager.update_quantity(sample_id, current_product.quantity + 10)
            manager.update_price(sample_id, current_product.price + 5.0)
            print(manager.get_product(sample_id))

    print("\nLowest 5 products by price:")
    for product in manager.get_all_products_sorted_by_price()[:5]:
        print(product)

    print("\nLow stock products (threshold = 5):")
    low_stock = manager.get_low_stock_products(5)
    print(f"Found {len(low_stock)} low stock products.")
    for product in low_stock[:5]:
        print(product)

    print(f"\nTotal inventory value: ${manager.total_inventory_value():,.2f}")

    if isinstance(manager.products, OptimizedHashTable):
        print(f"Hash capacity: {manager.products.capacity}")
        print(f"Collision count: {manager.products.collision_count()}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    dataset_file = resolve_data_file("online_retail_II.csv")

    demo(dataset_file)
    run_advanced_tests()

    if os.path.exists(dataset_file):
        compare_baseline_vs_optimized(dataset_file, raw_limit=10000)
        scaling_test(dataset_file, raw_sizes=[5000, 10000, 20000, 50000])
        stress_test(dataset_file, raw_limit=50000)
    else:
        print("\nDataset-dependent benchmarks skipped because the file was not found.")
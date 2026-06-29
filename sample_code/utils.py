from collections import Counter


def sort_by_frequency(items):
    """Sort a list of items by how often each item appears."""
    freq = Counter(items)
    return sorted(items, key=lambda x: freq[x], reverse=True)


def binary_search(arr, target):
    """Search for a target value in a sorted array using binary search."""
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1


def flatten_nested_list(nested):
    """Flatten a deeply nested list into a single flat list."""
    result = []
    for item in nested:
        if isinstance(item, list):
            result.extend(flatten_nested_list(item))
        else:
            result.append(item)
    return result


def remove_duplicates_preserve_order(lst):
    """Remove duplicate values from a list while keeping original order."""
    seen = set()
    return [x for x in lst if not (x in seen or seen.add(x))]


def chunk_list(lst, chunk_size):
    """Split a list into smaller chunks of a given size."""
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def merge_sorted_arrays(arr1, arr2):
    """Merge two sorted arrays into one sorted array."""
    result = []
    i = j = 0
    while i < len(arr1) and j < len(arr2):
        if arr1[i] <= arr2[j]:
            result.append(arr1[i])
            i += 1
        else:
            result.append(arr2[j])
            j += 1
    result.extend(arr1[i:])
    result.extend(arr2[j:])
    return result

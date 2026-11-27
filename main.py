import csv
from datetime import date
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data' / 'tasks.csv'
OUTPUT = BASE / 'outputs'
FIELDS = ['id', 'title', 'category', 'priority', 'created', 'due', 'status', 'completed']
CATEGORIES = ['Study', 'Coding', 'Personal', 'Health']
PRIORITIES = ['High', 'Medium', 'Low']
STATUSES = ['Pending', 'Completed']


def validate(task):
    if not task['title'].strip():
        raise ValueError('Title cannot be empty.')
    for key, choices in [('category', CATEGORIES), ('priority', PRIORITIES), ('status', STATUSES)]:
        if task[key] not in choices:
            raise ValueError(f'Invalid {key}. Choose: {", ".join(choices)}')
    created = date.fromisoformat(task['created'])
    due = date.fromisoformat(task['due'])
    if due < created or task['created'] != created.isoformat() or task['due'] != due.isoformat():
        raise ValueError('Use YYYY-MM-DD; due date must not precede creation.')
    if task['status'] == 'Completed':
        completed = date.fromisoformat(task['completed'])
        if not created <= completed <= date.today() or task['completed'] != completed.isoformat():
            raise ValueError('Completion date must be between creation and today.')
    elif task['completed']:
        raise ValueError('Pending tasks cannot have a completion date.')


def load_tasks():
    if not DATA.exists():
        return []
    with DATA.open(newline='', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != FIELDS:
            raise ValueError('Invalid CSV header; original file was not changed.')
        tasks = list(reader)
    for task in tasks:
        if None in task or any(task.get(key) is None for key in FIELDS):
            raise ValueError('Malformed CSV row.')
        if int(task['id']) < 1:
            raise ValueError('Task ID must be positive.')
        validate(task)
    if len({int(t['id']) for t in tasks}) != len(tasks):
        raise ValueError('Duplicate task IDs in CSV.')
    return tasks


def save_tasks(tasks):
    DATA.parent.mkdir(parents=True, exist_ok=True)
    temporary = DATA.with_suffix('.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(tasks)
    temporary.replace(DATA)


def add_task(tasks, title, category, priority, due):
    new_id = max([int(t['id']) for t in tasks], default=0) + 1
    task = dict(id=str(new_id), title=title.strip(), category=category,
                priority=priority, created=date.today().isoformat(), due=due,
                status='Pending', completed='')
    validate(task)
    tasks.append(task)
    return task


def find_task(tasks, task_id):
    for task in tasks:
        if int(task['id']) == int(task_id):
            return task
    raise ValueError('Task ID not found.')


def update_task(tasks, task_id, **changes):
    task = find_task(tasks, task_id)
    updated = {**task, **changes}
    if updated['status'] == 'Completed':
        updated['completed'] = updated['completed'] or date.today().isoformat()
    else:
        updated['completed'] = ''
    validate(updated)
    task.update(updated)


def delete_task(tasks, task_id):
    tasks.remove(find_task(tasks, task_id))


def search_tasks(tasks, keyword):
    return [t for t in tasks if keyword.casefold() in ' '.join(
        [t['title'], t['category'], t['priority'], t['status']]).casefold()]


def display(tasks):
    if not tasks:
        print('No tasks found.')
        return
    ordered = sorted(tasks, key=lambda t: (t['status'] == 'Completed',
                     PRIORITIES.index(t['priority']), t['due']))
    print(pd.DataFrame(ordered)[FIELDS].fillna('').to_string(index=False))


def analyze(tasks):
    if not tasks:
        print('No tasks available for analysis.')
        return
    frame = pd.DataFrame(tasks)
    done = frame[frame['status'] == 'Completed'].copy()
    total = len(frame)
    rate = 100 * len(done) / total
    overdue = ((frame['status'] == 'Pending') & (frame['due'] < date.today().isoformat())).sum()
    on_time = (done['completed'] <= done['due']).sum()
    print(f'Total: {total} | Completed: {len(done)} | Pending: {total-len(done)}')
    print(f'Completion rate: {rate:.1f}% | Overdue pending: {overdue}')
    print(f'On-time completed: {on_time}/{len(done)}')
    by_category = pd.crosstab(frame['category'], frame['status']).reindex(
        index=CATEGORIES, columns=STATUSES, fill_value=0)
    print(by_category.to_string())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    by_category.to_csv(OUTPUT / 'category_summary.csv')
    ax = by_category.plot.bar(stacked=True, color=['#E6A23C', '#16877B'], figsize=(8, 4))
    ax.set(title='Tasks by category and status', xlabel='Category', ylabel='Number of tasks')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT / 'category_status.png', dpi=150)
    plt.close()
    if not done.empty:
        daily = done.groupby('completed').size()
        days = pd.date_range(daily.index.min(), daily.index.max())
        daily.index = pd.to_datetime(daily.index)
        daily = daily.reindex(days, fill_value=0)
        daily.to_csv(OUTPUT / 'daily_summary.csv', header=['completed_tasks'])
        ax = daily.plot(marker='o', color='#16877B', figsize=(8, 4), x_compat=True)
        ax.set(title='Daily task completion trend', xlabel='Completion date', ylabel='Tasks completed')
        ax.set_ylim(bottom=0)
        ax.yaxis.get_major_locator().set_params(integer=True)
        plt.tight_layout()
        plt.savefig(OUTPUT / 'completion_trend.png', dpi=150)
        plt.close()
    else:
        for filename in ['daily_summary.csv', 'completion_trend.png']:
            (OUTPUT / filename).unlink(missing_ok=True)
        print('No completed tasks yet; trend chart skipped.')
    print('Reports saved in outputs/.')


def main():
    try:
        tasks = load_tasks()
    except (OSError, ValueError) as error:
        print('Cannot load tasks:', error)
        return
    while True:
        print('\n1 Add  2 Update  3 Delete  4 Search  5 Display  6 Analyze  7 Exit')
        try:
            choice = input('Choose: ').strip()
            if choice == '7':
                print('Goodbye!')
                break
            if choice in ['1', '2', '3']:
                working = [t.copy() for t in tasks]
                if choice == '1':
                    add_task(working, input('Title: '), input('Category (Study/Coding/Personal/Health): '),
                             input('Priority (High/Medium/Low): '), input('Due (YYYY-MM-DD): '))
                elif choice == '2':
                    task_id = input('Task ID: ')
                    old = find_task(working, task_id)
                    changes = {}
                    for key in ['title', 'category', 'priority', 'due', 'status']:
                        value = input(f'{key} [{old[key]}] (Enter to keep): ').strip()
                        if value:
                            changes[key] = value
                    update_task(working, task_id, **changes)
                else:
                    delete_task(working, input('Task ID: '))
                save_tasks(working)
                tasks = working
                print('Saved successfully.')
            elif choice == '4':
                display(search_tasks(tasks, input('Search keyword: ')))
            elif choice == '5':
                display(tasks)
            elif choice == '6':
                analyze(tasks)
            else:
                print('Invalid choice. Select 1 to 7.')
        except (ValueError, OSError) as error:
            print('Error:', error)
        except (EOFError, KeyboardInterrupt):
            print('\nSession ended.')
            break


if __name__ == '__main__':
    main()

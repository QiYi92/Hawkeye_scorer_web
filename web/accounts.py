"""Account lifecycle commands for the database administrator."""
import argparse
from getpass import getpass
import os

from .auth import HASHER, NAME, valid_password
from .auth_store import audit, auth_store, revoke_account
from .store import is_postgres


def manage(store, command, username, role=None, password=None):
    key = username.lower()
    password_hash = HASHER.hash(password) if password is not None else None
    if is_postgres(store.connection):
        from .postgres_auth import manage as manage_postgres
        return manage_postgres(store, command, username, role, password_hash)
    with store.cursor() as cursor:
        account = cursor.execute(
            'SELECT id, enabled, role FROM dbo.AuthUsers WITH (UPDLOCK, HOLDLOCK) '
            'WHERE name_key = CONVERT(varchar(32), ?)', key,
        ).fetchone()
        if command == 'create':
            if account:
                raise ValueError('账号已存在')
            cursor.execute(
                'INSERT dbo.AuthUsers (username, name_key, password_hash, role, temporary_until) '
                'VALUES (?, ?, ?, ?, DATEADD(hour, 24, SYSUTCDATETIME()))', username, key, password_hash, role,
            )
        else:
            if not account:
                raise ValueError('账号不存在')
            if account.enabled and account.role == 'admin' and (
                command == 'disable' or (command == 'role' and role != 'admin')
            ):
                count = cursor.execute("SELECT COUNT(*) FROM dbo.AuthUsers WITH (UPDLOCK, HOLDLOCK) "
                                       "WHERE role = 'admin' AND enabled = 1").fetchone()[0]
                if count <= 1:
                    raise ValueError('至少保留一个启用的管理员')
            if command == 'reset':
                cursor.execute('UPDATE dbo.AuthUsers SET password_hash = ?, must_change = 1, '
                               'temporary_until = DATEADD(hour, 24, SYSUTCDATETIME()) WHERE id = ?',
                               password_hash, account.id)
            elif command == 'role':
                cursor.execute('UPDATE dbo.AuthUsers SET role = ? WHERE id = ?', role, account.id)
            else:
                cursor.execute('UPDATE dbo.AuthUsers SET enabled = ? WHERE id = ?', command == 'enable', account.id)
            revoke_account(cursor, account.id)
        audit(cursor, key, 'account_' + command, 'success')


def cleanup(store):
    if is_postgres(store.connection):
        from .postgres_auth import cleanup as cleanup_postgres
        return cleanup_postgres(store)
    with store.cursor() as cursor:
        cursor.execute('DELETE FROM dbo.AuthSessions WHERE expires_at <= SYSUTCDATETIME() '
                       'OR revoked_at IS NOT NULL OR last_active <= DATEADD(minute, -30, SYSUTCDATETIME())')
        cursor.execute('DELETE FROM dbo.AuthThrottle WHERE window_start <= DATEADD(day, -1, SYSUTCDATETIME())')
        cursor.execute('DELETE FROM dbo.AuthAudit WHERE occurred_at <= DATEADD(day, -90, SYSUTCDATETIME())')


def main():
    parser = argparse.ArgumentParser(description='管理鹰眼账号')
    commands = parser.add_subparsers(dest='command', required=True)
    for action in ('create', 'reset', 'enable', 'disable', 'role'):
        command = commands.add_parser(action)
        command.add_argument('username')
        if action in ('create', 'role'):
            command.add_argument('--role', choices=('admin', 'operator'), required=True)
    commands.add_parser('cleanup')
    args = parser.parse_args()
    connection = os.getenv('HAWKEYE_AUTH_ADMIN_POSTGRES_URL') or os.getenv('HAWKEYE_AUTH_ADMIN_CONNECTION')
    if not connection:
        parser.error('请配置 HAWKEYE_AUTH_ADMIN_POSTGRES_URL 或 HAWKEYE_AUTH_ADMIN_CONNECTION')
    store = auth_store(connection)
    if args.command == 'cleanup':
        cleanup(store)
        return
    if not NAME.fullmatch(args.username):
        parser.error('账号名称格式无效')
    password = None
    if args.command in ('create', 'reset'):
        password = getpass('临时密码（9–128 字符，包含英文字母和数字）: ')
        if not valid_password(password):
            parser.error('密码须为 9–128 个字符，且至少包含一个英文字母和一个数字')
        if password != getpass('确认临时密码: '):
            parser.error('两次输入的密码不同')
    try:
        manage(store, args.command, args.username, getattr(args, 'role', None), password)
    except ValueError as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()

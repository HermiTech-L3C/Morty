from tools import robot_table


def test_robot_tables_are_up_to_date():
    assert robot_table.main(["--check"]) == 0

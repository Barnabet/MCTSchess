#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "chess.hpp"

namespace py = pybind11;
using namespace chess;

// Expose a minimal fast chess board for MCTS hot path.
// Key operations: make/unmake move, legal moves, game over, piece queries.

struct FastMove {
    Move move;

    FastMove() : move() {}
    FastMove(Move m) : move(m) {}

    int from_sq() const { return move.from().index(); }
    int to_sq() const { return move.to().index(); }
    uint16_t raw() const { return move.move(); }

    bool is_promotion() const { return move.typeOf() == Move::PROMOTION; }

    // Promotion piece: 0=knight, 1=bishop, 2=rook, 3=queen
    int promotion_type() const {
        auto pt = move.promotionType();
        if (pt == PieceType::KNIGHT) return 0;
        if (pt == PieceType::BISHOP) return 1;
        if (pt == PieceType::ROOK) return 2;
        if (pt == PieceType::QUEEN) return 3;
        return -1;
    }

    bool is_castling() const { return move.typeOf() == Move::CASTLING; }
    bool is_enpassant() const { return move.typeOf() == Move::ENPASSANT; }

    std::string uci() const {
        // Manual UCI string to avoid Board dependency
        std::string s;
        int f = move.from().index();
        int t = move.to().index();
        s += (char)('a' + (f % 8));
        s += (char)('1' + (f / 8));
        s += (char)('a' + (t % 8));
        s += (char)('1' + (t / 8));
        if (is_promotion()) {
            const char promo[] = "nbrq";
            s += promo[promotion_type()];
        }
        return s;
    }
};

struct FastBoard {
    Board board;

    FastBoard() : board() {}
    FastBoard(const std::string& fen) : board(fen) {}
    FastBoard(const FastBoard& other) : board(other.board) {}

    void set_fen(const std::string& fen) { board.setFen(fen); }
    std::string get_fen() const { return board.getFen(); }

    void make_move(const FastMove& m) { board.makeMove<false>(m.move); }
    void unmake_move(const FastMove& m) { board.unmakeMove(m.move); }

    // Get all legal moves
    std::vector<FastMove> legal_moves() const {
        Movelist ml;
        movegen::legalmoves(ml, board);
        std::vector<FastMove> result;
        result.reserve(ml.size());
        for (size_t i = 0; i < ml.size(); i++) {
            result.emplace_back(ml[i]);
        }
        return result;
    }

    int legal_move_count() const {
        Movelist ml;
        movegen::legalmoves(ml, board);
        return ml.size();
    }

    // Game over: returns (is_over, result)
    // result: 0=draw, 1=current player wins, -1=current player loses
    std::pair<bool, int> is_game_over() const {
        auto [reason, result] = board.isGameOver();
        if (reason == GameResultReason::NONE) return {false, 0};
        if (result == GameResult::DRAW) return {true, 0};
        if (result == GameResult::WIN) return {true, 1};
        return {true, -1}; // LOSE
    }

    bool in_check() const { return board.inCheck(); }

    // Side to move: 0=white, 1=black
    int side_to_move() const { return board.sideToMove() == Color::WHITE ? 0 : 1; }

    // Piece at square (0-63). Returns (piece_type, color) or (-1, -1) if empty
    // piece_type: 0=pawn, 1=knight, 2=bishop, 3=rook, 4=queen, 5=king
    std::pair<int, int> piece_at(int sq) const {
        auto piece = board.at(Square(sq));
        if (piece == Piece::NONE) return {-1, -1};

        int pt = -1;
        auto ptype = piece.type();
        if (ptype == PieceType::PAWN) pt = 0;
        else if (ptype == PieceType::KNIGHT) pt = 1;
        else if (ptype == PieceType::BISHOP) pt = 2;
        else if (ptype == PieceType::ROOK) pt = 3;
        else if (ptype == PieceType::QUEEN) pt = 4;
        else if (ptype == PieceType::KING) pt = 5;

        int color = piece.color() == Color::WHITE ? 0 : 1;
        return {pt, color};
    }

    // Get bitboard for a piece type and color as uint64
    uint64_t pieces_bb(int piece_type, int color) const {
        static const PieceType pts[] = {
            PieceType::PAWN, PieceType::KNIGHT, PieceType::BISHOP,
            PieceType::ROOK, PieceType::QUEEN, PieceType::KING
        };
        Color c = color == 0 ? Color::WHITE : Color::BLACK;
        return board.pieces(pts[piece_type], c).getBits();
    }

    // Castling rights as 4 bools: [WK, WQ, BK, BQ]
    std::array<bool, 4> castling_rights() const {
        auto cr = board.castlingRights();
        return {
            cr.has(Color::WHITE, Board::CastlingRights::Side::KING_SIDE),
            cr.has(Color::WHITE, Board::CastlingRights::Side::QUEEN_SIDE),
            cr.has(Color::BLACK, Board::CastlingRights::Side::KING_SIDE),
            cr.has(Color::BLACK, Board::CastlingRights::Side::QUEEN_SIDE),
        };
    }

    // En passant square index (0-63), or -1 if none
    int ep_square() const {
        auto sq = board.enpassantSq();
        if (sq == Square::NO_SQ) return -1;
        return sq.index();
    }

    int halfmove_clock() const { return board.halfMoveClock(); }

    // Build the 21-plane board tensor directly in C++ (massive speedup)
    // Returns numpy array of shape (21, 8, 8) float32
    py::array_t<float> to_tensor() const {
        auto result = py::array_t<float>({21, 8, 8});
        auto buf = result.mutable_unchecked<3>();

        // Zero initialize
        for (int p = 0; p < 21; p++)
            for (int r = 0; r < 8; r++)
                for (int f = 0; f < 8; f++)
                    buf(p, r, f) = 0.0f;

        bool white_to_move = board.sideToMove() == Color::WHITE;
        Color us = board.sideToMove();
        Color them = ~us;

        static const PieceType pts[] = {
            PieceType::PAWN, PieceType::KNIGHT, PieceType::BISHOP,
            PieceType::ROOK, PieceType::QUEEN, PieceType::KING
        };

        // Planes 0-5: own pieces, 6-11: opponent pieces
        for (int i = 0; i < 6; i++) {
            uint64_t own_bb = board.pieces(pts[i], us).getBits();
            uint64_t opp_bb = board.pieces(pts[i], them).getBits();
            while (own_bb) {
                int sq = __builtin_ctzll(own_bb);
                int rank = sq / 8, file = sq % 8;
                if (!white_to_move) rank = 7 - rank;
                buf(i, rank, file) = 1.0f;
                own_bb &= own_bb - 1;
            }
            while (opp_bb) {
                int sq = __builtin_ctzll(opp_bb);
                int rank = sq / 8, file = sq % 8;
                if (!white_to_move) rank = 7 - rank;
                buf(6 + i, rank, file) = 1.0f;
                opp_bb &= opp_bb - 1;
            }
        }

        // Planes 12-13: repetition (skip for MCTS scratch boards — always 0)

        // Planes 14-17: castling rights (from current player perspective)
        auto cr = board.castlingRights();
        if (white_to_move) {
            if (cr.has(Color::WHITE, Board::CastlingRights::Side::KING_SIDE))
                for (int r=0;r<8;r++) for(int f=0;f<8;f++) buf(14,r,f) = 1.0f;
            if (cr.has(Color::WHITE, Board::CastlingRights::Side::QUEEN_SIDE))
                for (int r=0;r<8;r++) for(int f=0;f<8;f++) buf(15,r,f) = 1.0f;
            if (cr.has(Color::BLACK, Board::CastlingRights::Side::KING_SIDE))
                for (int r=0;r<8;r++) for(int f=0;f<8;f++) buf(16,r,f) = 1.0f;
            if (cr.has(Color::BLACK, Board::CastlingRights::Side::QUEEN_SIDE))
                for (int r=0;r<8;r++) for(int f=0;f<8;f++) buf(17,r,f) = 1.0f;
        } else {
            if (cr.has(Color::BLACK, Board::CastlingRights::Side::KING_SIDE))
                for (int r=0;r<8;r++) for(int f=0;f<8;f++) buf(14,r,f) = 1.0f;
            if (cr.has(Color::BLACK, Board::CastlingRights::Side::QUEEN_SIDE))
                for (int r=0;r<8;r++) for(int f=0;f<8;f++) buf(15,r,f) = 1.0f;
            if (cr.has(Color::WHITE, Board::CastlingRights::Side::KING_SIDE))
                for (int r=0;r<8;r++) for(int f=0;f<8;f++) buf(16,r,f) = 1.0f;
            if (cr.has(Color::WHITE, Board::CastlingRights::Side::QUEEN_SIDE))
                for (int r=0;r<8;r++) for(int f=0;f<8;f++) buf(17,r,f) = 1.0f;
        }

        // Plane 18: en passant
        auto ep = board.enpassantSq();
        if (ep != Square::NO_SQ) {
            int rank = ep.index() / 8, file = ep.index() % 8;
            if (!white_to_move) rank = 7 - rank;
            buf(18, rank, file) = 1.0f;
        }

        // Plane 19: halfmove clock
        float hmc = board.halfMoveClock() / 100.0f;
        for (int r=0;r<8;r++) for(int f=0;f<8;f++) buf(19,r,f) = hmc;

        // Plane 20: color (1 if white to move)
        if (white_to_move)
            for (int r=0;r<8;r++) for(int f=0;f<8;f++) buf(20,r,f) = 1.0f;

        return result;
    }

    // Convert a FastMove to our policy index (same encoding as move_encoding.py)
    int move_to_index(const FastMove& fm) const {
        int from_sq = fm.move.from().index();
        int to_sq = fm.move.to().index();
        bool is_black = board.sideToMove() == Color::BLACK;

        // Flip squares for black
        if (is_black) {
            from_sq = from_sq ^ 56; // flip rank
            to_sq = to_sq ^ 56;
        }

        int from_file = from_sq % 8, from_rank = from_sq / 8;
        int to_file = to_sq % 8, to_rank = to_sq / 8;
        int df = to_file - from_file;
        int dr = to_rank - from_rank;

        // Underpromotion check
        if (fm.is_promotion() && fm.promotion_type() != 3) { // not queen
            int piece_idx = fm.promotion_type(); // 0=N, 1=B, 2=R
            int dir_idx;
            if (df == 0) dir_idx = 0;
            else if (df == 1) dir_idx = 1;
            else dir_idx = 2; // df == -1
            int plane = 64 + dir_idx * 3 + piece_idx;
            return plane * 64 + from_sq;
        }

        // Knight move check
        static const int knight_df[] = {1, 2, 2, 1, -1, -2, -2, -1};
        static const int knight_dr[] = {2, 1, -1, -2, -2, -1, 1, 2};
        for (int i = 0; i < 8; i++) {
            if (df == knight_df[i] && dr == knight_dr[i]) {
                int plane = 56 + i;
                return plane * 64 + from_sq;
            }
        }

        // Queen-type move (includes queen promotions, pawn pushes, king moves)
        int sf = df > 0 ? 1 : (df < 0 ? -1 : 0);
        int sr = dr > 0 ? 1 : (dr < 0 ? -1 : 0);

        // Direction index: N, NE, E, SE, S, SW, W, NW
        static const int dir_sf[] = {0, 1, 1, 1, 0, -1, -1, -1};
        static const int dir_sr[] = {1, 1, 0, -1, -1, -1, 0, 1};
        int dir_idx = -1;
        for (int i = 0; i < 8; i++) {
            if (sf == dir_sf[i] && sr == dir_sr[i]) {
                dir_idx = i;
                break;
            }
        }

        int distance = std::max(std::abs(df), std::abs(dr));
        int plane = dir_idx * 7 + (distance - 1);
        return plane * 64 + from_sq;
    }
};


PYBIND11_MODULE(fast_chess, m) {
    m.doc() = "Fast C++ chess library for MCTS (wraps Disservin/chess-library)";

    py::class_<FastMove>(m, "FastMove")
        .def(py::init<>())
        .def_property_readonly("from_sq", &FastMove::from_sq)
        .def_property_readonly("to_sq", &FastMove::to_sq)
        .def_property_readonly("raw", &FastMove::raw)
        .def_property_readonly("is_promotion", &FastMove::is_promotion)
        .def_property_readonly("promotion_type", &FastMove::promotion_type)
        .def_property_readonly("is_castling", &FastMove::is_castling)
        .def_property_readonly("is_enpassant", &FastMove::is_enpassant)
        .def_property_readonly("uci", &FastMove::uci)
        .def("__repr__", [](const FastMove& m) { return "FastMove(" + m.uci() + ")"; });

    py::class_<FastBoard>(m, "FastBoard")
        .def(py::init<>())
        .def(py::init<const std::string&>())
        .def(py::init<const FastBoard&>())
        .def("set_fen", &FastBoard::set_fen)
        .def("get_fen", &FastBoard::get_fen)
        .def("make_move", &FastBoard::make_move)
        .def("unmake_move", &FastBoard::unmake_move)
        .def("legal_moves", &FastBoard::legal_moves)
        .def("legal_move_count", &FastBoard::legal_move_count)
        .def("is_game_over", &FastBoard::is_game_over)
        .def("in_check", &FastBoard::in_check)
        .def("side_to_move", &FastBoard::side_to_move)
        .def("piece_at", &FastBoard::piece_at)
        .def("pieces_bb", &FastBoard::pieces_bb)
        .def("castling_rights", &FastBoard::castling_rights)
        .def("ep_square", &FastBoard::ep_square)
        .def("halfmove_clock", &FastBoard::halfmove_clock)
        .def("to_tensor", &FastBoard::to_tensor)
        .def("move_to_index", &FastBoard::move_to_index)
        .def("copy", [](const FastBoard& b) { return FastBoard(b); })
        .def("__repr__", [](const FastBoard& b) { return "FastBoard(" + b.get_fen() + ")"; });
}
